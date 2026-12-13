"""Bounded protocol-4 DCP metadata parser; source candidate only, NOT_RUN.

No Torch/NumPy imports, pickle.Unpickler, torch.load, filesystem access, tensor
allocation, or generic pickle fallback. The VM handles only observed DCP metadata
opcodes and emits immutable/plain normalized records.
"""
from __future__ import annotations

from dataclasses import dataclass
import pickletools

MAX_INPUT_BYTES = 8 << 20
MAX_OPS = 200_000
MAX_NODES = 100_000
MAX_MEMO = 50_000
MAX_CONTAINER_ITEMS = 30_000
MAX_TEXT_BYTES = 4 << 20
MAX_ONE_STRING_BYTES = 4096
MAX_INT_BITS = 63
MAX_RANK = 32
MAX_DIM = (1 << MAX_INT_BITS) - 1
MAX_DEPTH = 64
MAX_GRAPH_EDGES = 100_000

class MetadataDecodeError(ValueError):
    pass

@dataclass(frozen=True)
class TensorPropertiesView:
    dtype: str
    layout: str
    requires_grad: bool
    memory_format: str
    pin_memory: bool

@dataclass(frozen=True)
class ChunkView:
    offsets: tuple
    sizes: tuple

@dataclass(frozen=True)
class TensorMetadataView:
    kind: str
    dtype: str
    shape: tuple
    chunks: tuple
    layout: str

@dataclass(frozen=True)
class BytesMetadataView:
    kind: str = "bytes"

@dataclass(frozen=True)
class StorageRowView:
    fqn: str
    index_offset: tuple | None
    index_hint: int | None
    relative_path: str
    offset: int
    length: int
    transform_descriptors: tuple | None

@dataclass(frozen=True)
class MetadataView:
    state: dict
    storage_rows: tuple
    version: str | None

@dataclass(frozen=True)
class _Global:
    module: str
    name: str

@dataclass(frozen=True)
class _DType:
    name: str

@dataclass(frozen=True)
class _Layout:
    name: str

@dataclass(frozen=True)
class _MemoryFormat:
    name: str

@dataclass(frozen=True)
class _Size:
    values: tuple

@dataclass(frozen=True)
class _PathProxy:
    parts: tuple

class _Proxy:
    _fields = frozenset()
    def __init__(self):
        self._state = None
    def set_state(self, state):
        if self._state is not None:
            raise MetadataDecodeError("proxy BUILD repeated")
        if not isinstance(state, dict) or set(state) - self._fields:
            raise MetadataDecodeError("proxy state fields invalid")
        self._validate(state)
        self._state = dict(state)
    def _validate(self, state):
        pass
    def need(self):
        if self._state is None:
            raise MetadataDecodeError("proxy used before BUILD")
        return self._state

class _Metadata(_Proxy):
    _fields = frozenset(("state_dict_metadata", "planner_data", "storage_data", "storage_meta", "version"))
    def _validate(self, s):
        if "state_dict_metadata" not in s or type(s["state_dict_metadata"]) is not dict:
            raise MetadataDecodeError("Metadata.state_dict_metadata invalid")
        if s.get("planner_data") is not None and type(s.get("planner_data")) not in (dict, list, tuple, str, int, float, bool, bytes):
            raise MetadataDecodeError("planner_data root type unsupported")
        if s.get("storage_data") is not None and type(s.get("storage_data")) is not dict:
            raise MetadataDecodeError("Metadata.storage_data invalid")
        if s.get("storage_meta") is not None and not isinstance(s.get("storage_meta"), _StorageMeta):
            raise MetadataDecodeError("Metadata.storage_meta type invalid")
        if s.get("version") is not None and type(s.get("version")) is not str:
            raise MetadataDecodeError("Metadata.version invalid")

class _TensorProperties(_Proxy):
    _fields = frozenset(("dtype", "layout", "requires_grad", "memory_format", "pin_memory"))
    def set_state(self, state):
        if self._state is not None or type(state) is not tuple or len(state) != 5:
            raise MetadataDecodeError("TensorProperties state tuple invalid")
        dtype, layout, grad, memory, pin = state
        if not isinstance(dtype, _DType) or not isinstance(layout, _Layout) or layout.name != "strided":
            raise MetadataDecodeError("TensorProperties dtype/layout unsupported")
        if type(grad) is not bool or type(pin) is not bool or not isinstance(memory, _MemoryFormat):
            raise MetadataDecodeError("TensorProperties flags invalid")
        self._state = {"dtype": dtype, "layout": layout, "requires_grad": grad,
                       "memory_format": memory, "pin_memory": pin}

class _TensorStorageMetadata(_Proxy):
    _fields = frozenset(("properties", "size", "chunks"))
    def _validate(self, s):
        if (not isinstance(s.get("properties"), _TensorProperties)
                or not isinstance(s.get("size"), _Size)
                or type(s.get("chunks")) is not list
                or any(not isinstance(c, _ChunkStorageMetadata) for c in s["chunks"])):
            raise MetadataDecodeError("TensorStorageMetadata state invalid")

class _BytesStorageMetadata(_Proxy):
    _fields = frozenset()
    def need(self):
        # A stateless dataclass may be serialized as NEWOBJ without BUILD.
        return {} if self._state is None else super().need()
    def _validate(self, s):
        if s:
            raise MetadataDecodeError("BytesStorageMetadata state must be empty")

class _ChunkStorageMetadata(_Proxy):
    _fields = frozenset(("offsets", "sizes"))
    def _validate(self, s):
        if not isinstance(s.get("offsets"), _Size) or not isinstance(s.get("sizes"), _Size):
            raise MetadataDecodeError("ChunkStorageMetadata dimensions invalid")
        if len(s["offsets"].values) != len(s["sizes"].values):
            raise MetadataDecodeError("chunk offset/size rank mismatch")

class _MetadataIndex(_Proxy):
    _fields = frozenset(("fqn", "offset", "index"))
    def _validate(self, s):
        if type(s.get("fqn")) is not str or not s["fqn"]:
            raise MetadataDecodeError("MetadataIndex FQN invalid")
        if s.get("offset") is not None and not isinstance(s["offset"], _Size):
            raise MetadataDecodeError("MetadataIndex offset invalid")
        if s.get("index") is not None and (type(s["index"]) is not int or s["index"] < 0):
            raise MetadataDecodeError("MetadataIndex hint invalid")
    def __hash__(self):
        s = self.need()
        off = s.get("offset")
        return hash((s["fqn"], None if off is None else off.values))
    def __eq__(self, other):
        if not isinstance(other, _MetadataIndex):
            return NotImplemented
        a, b = self.need(), other.need()
        return (a["fqn"], a.get("offset")) == (b["fqn"], b.get("offset"))

class _StorageInfo(_Proxy):
    _fields = frozenset(("relative_path", "offset", "length", "transform_descriptors"))
    def _validate(self, s):
        if type(s.get("relative_path")) is not str or not s["relative_path"]:
            raise MetadataDecodeError("storage relative_path invalid")
        if type(s.get("offset")) is not int or s["offset"] < 0:
            raise MetadataDecodeError("storage offset invalid")
        if type(s.get("length")) is not int or s["length"] <= 0:
            raise MetadataDecodeError("storage length invalid")
        trans = s.get("transform_descriptors")
        if trans is not None and (type(trans) not in (list, tuple)
                or any(type(x) is not str for x in trans)):
            raise MetadataDecodeError("transform descriptors invalid")

class _StorageMeta(_Proxy):
    _fields = frozenset(("checkpoint_id", "save_id", "load_id", "modules"))
    def _validate(self, s):
        # Path-like checkpoint identifiers are intentionally not resolved or followed.
        if s.get("checkpoint_id") is not None and type(s["checkpoint_id"]) not in (str, _PathProxy):
            raise MetadataDecodeError("StorageMeta checkpoint_id path type unsupported")
        for k in ("save_id", "load_id"):
            if s.get(k) is not None and type(s[k]) is not str:
                raise MetadataDecodeError("StorageMeta id invalid")
        if s.get("modules") is not None and (type(s["modules"]) is not list
                or any(type(x) is not str for x in s["modules"])):
            raise MetadataDecodeError("StorageMeta modules invalid")

_PROXY_GLOBALS = {
    ("torch.distributed.checkpoint.metadata", "Metadata"): _Metadata,
    ("torch.distributed.checkpoint.metadata", "TensorProperties"): _TensorProperties,
    ("torch.distributed.checkpoint.metadata", "TensorStorageMetadata"): _TensorStorageMetadata,
    ("torch.distributed.checkpoint.metadata", "BytesStorageMetadata"): _BytesStorageMetadata,
    ("torch.distributed.checkpoint.metadata", "ChunkStorageMetadata"): _ChunkStorageMetadata,
    ("torch.distributed.checkpoint.metadata", "MetadataIndex"): _MetadataIndex,
    ("torch.distributed.checkpoint.metadata", "StorageMeta"): _StorageMeta,
    ("torch.distributed.checkpoint.filesystem", "_StorageInfo"): _StorageInfo,
}
_DTYPE_NAMES = frozenset(("bool", "uint8", "int8", "int16", "int32", "int64", "float16",
                          "bfloat16", "float32", "float64", "complex64", "complex128"))
_MEMORY_NAMES = frozenset(("TORCH_CONTIGUOUS_FORMAT", "TORCH_CHANNELS_LAST", "TORCH_PRESERVE_FORMAT"))

_MARK = object()

def _uint(value, label, minimum=0, maximum=(1 << 63) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise MetadataDecodeError(label + " integer invalid")
    return value

def _shape(value):
    if not isinstance(value, (tuple, list, _Size)):
        raise MetadataDecodeError("torch.Size argument invalid")
    seq = value.values if isinstance(value, _Size) else value
    if len(seq) > MAX_RANK:
        raise MetadataDecodeError("tensor rank exceeds cap")
    return _Size(tuple(_uint(dim, "dimension", 0, MAX_DIM) for dim in seq))

def _global(module, name):
    if (module, name) in _PROXY_GLOBALS:
        return _Global(module, name)
    if module == "torch" and name in _DTYPE_NAMES:
        return _DType(name)
    if module == "torch" and name == "strided":
        return _Layout("strided")
    if module == "torch.serialization" and name == "_get_layout":
        return _Global(module, name)
    if module == "torch.distributed.checkpoint.metadata" and name == "_MEM_FORMAT_ENCODING":
        return _Global(module, name)
    if module == "torch" and name == "Size":
        return _Global(module, name)
    if module in ("pathlib", "pathlib._local") and name in ("PosixPath", "PurePosixPath"):
        return _Global(module, name)
    raise MetadataDecodeError("pickle GLOBAL rejected: " + module + "." + name)

def _reduce(fn, args):
    if not isinstance(fn, _Global) or type(args) is not tuple:
        raise MetadataDecodeError("REDUCE target/arguments rejected")
    if (fn.module, fn.name) == ("torch", "Size"):
        if len(args) != 1:
            raise MetadataDecodeError("torch.Size constructor arity invalid")
        return _shape(args[0])
    if (fn.module, fn.name) == ("torch.serialization", "_get_layout"):
        if len(args) != 1 or args[0] != "torch.strided":
            raise MetadataDecodeError("Torch layout constructor rejected")
        return _Layout("strided")
    if (fn.module, fn.name) in (("pathlib", "PosixPath"), ("pathlib._local", "PosixPath"),
                                ("pathlib", "PurePosixPath"), ("pathlib._local", "PurePosixPath")):
        if len(args) > 64 or any(type(x) is not str or len(x.encode("utf-8")) > 255 or "\x00" in x for x in args):
            raise MetadataDecodeError("path proxy parts rejected")
        return _PathProxy(tuple(args))
    if (fn.module, fn.name) == ("torch.distributed.checkpoint.metadata", "_MEM_FORMAT_ENCODING"):
        if len(args) != 1 or type(args[0]) is not int or args[0] not in (0, 1, 2):
            raise MetadataDecodeError("memory format enum rejected")
        return _MemoryFormat(("TORCH_CONTIGUOUS_FORMAT", "TORCH_CHANNELS_LAST",
                              "TORCH_PRESERVE_FORMAT")[args[0]])
    raise MetadataDecodeError("REDUCE target not callable by metadata VM")

def _has_cycle_or_depth(root):
    active, done = set(), set()
    stack = [(root, 0, False)]
    edges = 0
    while stack:
        obj, depth, leaving = stack.pop()
        oid = id(obj)
        if leaving:
            active.discard(oid); done.add(oid); continue
        if oid in active:
            raise MetadataDecodeError("metadata object graph cycle rejected")
        if depth > MAX_DEPTH:
            raise MetadataDecodeError("metadata object graph depth exceeds cap")
        if oid in done or type(obj) in (str, bytes, int, float, bool, type(None), _Global, _DType, _Layout, _MemoryFormat, _Size):
            continue
        active.add(oid); stack.append((obj, depth, True))
        children = []
        if type(obj) is dict:
            for k, v in obj.items(): children.extend((k, v))
        elif type(obj) in (tuple, list): children.extend(obj)
        elif isinstance(obj, _Proxy):
            if obj._state is not None: children.append(obj._state)
        edges += len(children)
        if edges > MAX_GRAPH_EDGES:
            raise MetadataDecodeError("metadata graph edge count exceeds cap")
        for child in reversed(children): stack.append((child, depth + 1, False))

def _push_node(counter):
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise MetadataDecodeError("pickle node count exceeds cap")

def _pairs(stack, mark_at):
    values = stack[mark_at + 1:]
    if len(values) % 2:
        raise MetadataDecodeError("SETITEMS pair count invalid")
    if len(values) // 2 > MAX_CONTAINER_ITEMS:
        raise MetadataDecodeError("dict entry count exceeds cap")
    return values

def _run_vm(raw):
    if type(raw) is not bytes or len(raw) > MAX_INPUT_BYTES:
        raise MetadataDecodeError("metadata bytes exceed cap")
    stack, memo = [], {}
    text_bytes = 0
    nodes = [0]
    ops = 0
    stopped = False
    saw_proto = False
    try:
        for op, arg, pos in pickletools.genops(raw):
            ops += 1
            if ops > MAX_OPS:
                raise MetadataDecodeError("pickle opcode count exceeds cap")
            name = op.name
            if name == "PROTO":
                if pos != 0 or arg != 4 or saw_proto: raise MetadataDecodeError("only pickle protocol 4 is admitted")
                saw_proto = True
                continue
            if name == "FRAME":
                if type(arg) is not int or arg > len(raw): raise MetadataDecodeError("pickle FRAME invalid")
                continue
            if name == "STOP":
                if not saw_proto or pos + 1 != len(raw) or len(stack) != 1:
                    raise MetadataDecodeError("pickle STOP/trailing bytes/stack invalid")
                stopped = True; break
            if name == "MARK": stack.append(_MARK)
            elif name == "POP":
                if not stack: raise MetadataDecodeError("POP underflow")
                stack.pop()
            elif name == "POP_MARK":
                m = max(i for i, x in enumerate(stack) if x is _MARK); del stack[m:]
            elif name == "DUP":
                if not stack: raise MetadataDecodeError("DUP underflow")
                stack.append(stack[-1])
            elif name in ("NONE", "NEWTRUE", "NEWFALSE"):
                stack.append(None if name == "NONE" else name == "NEWTRUE"); _push_node(nodes)
            elif name in ("BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4"):
                _uint(arg, "pickle integer", -(1 << 63), (1 << 63)-1)
                stack.append(arg); _push_node(nodes)
            elif name in ("BINFLOAT", "FLOAT"):
                if type(arg) not in (int, float): raise MetadataDecodeError("float opcode invalid")
                stack.append(float(arg)); _push_node(nodes)
            elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
                if type(arg) is not str: raise MetadataDecodeError("unicode opcode invalid")
                n = len(arg.encode("utf-8"))
                text_bytes += n
                if n > MAX_ONE_STRING_BYTES or text_bytes > MAX_TEXT_BYTES:
                    raise MetadataDecodeError("metadata text budget exceeded")
                stack.append(arg); _push_node(nodes)
            elif name in ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8"):
                if type(arg) is not bytes or len(arg) > MAX_ONE_STRING_BYTES:
                    raise MetadataDecodeError("metadata bytes atom exceeds cap")
                text_bytes += len(arg)
                if text_bytes > MAX_TEXT_BYTES: raise MetadataDecodeError("metadata text budget exceeded")
                stack.append(arg); _push_node(nodes)
            elif name in ("GLOBAL", "STACK_GLOBAL"):
                if name == "GLOBAL":
                    parts = arg.split(" ")
                    if len(parts) != 2: raise MetadataDecodeError("GLOBAL syntax invalid")
                    module, symbol = parts
                    if len(module) > 128 or len(symbol) > 128: raise MetadataDecodeError("GLOBAL name exceeds cap")
                else:
                    if len(stack) < 2 or type(stack[-1]) is not str or type(stack[-2]) is not str:
                        raise MetadataDecodeError("STACK_GLOBAL operands invalid")
                    symbol, module = stack.pop(), stack.pop()
                    if len(module) > 128 or len(symbol) > 128: raise MetadataDecodeError("GLOBAL name exceeds cap")
                stack.append(_global(module, symbol)); _push_node(nodes)
            elif name == "EMPTY_TUPLE": stack.append(()); _push_node(nodes)
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                count = int(name[-1])
                if len(stack) < count: raise MetadataDecodeError("TUPLE underflow")
                vals = tuple(stack[-count:]); del stack[-count:]; stack.append(vals); _push_node(nodes)
            elif name == "TUPLE":
                m = max(i for i, x in enumerate(stack) if x is _MARK)
                vals = tuple(stack[m+1:]); del stack[m:]; stack.append(vals); _push_node(nodes)
            elif name == "EMPTY_LIST": stack.append([]); _push_node(nodes)
            elif name == "APPEND":
                if len(stack) < 2 or type(stack[-2]) is not list: raise MetadataDecodeError("APPEND target invalid")
                target, value = stack[-2], stack[-1]
                if len(target) >= MAX_CONTAINER_ITEMS: raise MetadataDecodeError("list entry count exceeds cap")
                target.append(value); stack.pop(); _push_node(nodes)
            elif name == "APPENDS":
                m = max(i for i, x in enumerate(stack) if x is _MARK)
                if m == 0 or type(stack[m-1]) is not list: raise MetadataDecodeError("APPENDS target invalid")
                target, vals = stack[m-1], stack[m+1:]
                if len(target) + len(vals) > MAX_CONTAINER_ITEMS: raise MetadataDecodeError("list entry count exceeds cap")
                target.extend(vals); del stack[m:]; _push_node(nodes)
            elif name == "EMPTY_DICT": stack.append({}); _push_node(nodes)
            elif name == "SETITEM":
                if len(stack) < 3 or type(stack[-3]) is not dict: raise MetadataDecodeError("SETITEM target invalid")
                target, key, value = stack[-3:]
                if key in target: raise MetadataDecodeError("duplicate dictionary key rejected")
                if len(target) >= MAX_CONTAINER_ITEMS: raise MetadataDecodeError("dict entry count exceeds cap")
                target[key] = value; del stack[-2:]; _push_node(nodes)
            elif name == "SETITEMS":
                m = max(i for i, x in enumerate(stack) if x is _MARK)
                if m == 0 or type(stack[m-1]) is not dict: raise MetadataDecodeError("SETITEMS target invalid")
                target = stack[m-1]; vals = _pairs(stack, m)
                if len(target) + len(vals)//2 > MAX_CONTAINER_ITEMS: raise MetadataDecodeError("dict entry count exceeds cap")
                for i in range(0, len(vals), 2):
                    key, value = vals[i], vals[i+1]
                    if key in target: raise MetadataDecodeError("duplicate dictionary key rejected")
                    target[key] = value
                del stack[m:]; _push_node(nodes)
            elif name == "MEMOIZE":
                if not stack or len(memo) >= MAX_MEMO: raise MetadataDecodeError("MEMOIZE cap/stack invalid")
                memo[len(memo)] = stack[-1]
            elif name in ("BINPUT", "LONG_BINPUT"):
                if type(arg) is not int or not 0 <= arg < MAX_MEMO or not stack or arg in memo:
                    raise MetadataDecodeError("memo write rejected")
                memo[arg] = stack[-1]
            elif name in ("BINGET", "LONG_BINGET"):
                if type(arg) is not int or arg not in memo: raise MetadataDecodeError("memo read rejected")
                stack.append(memo[arg])
            elif name == "REDUCE":
                if len(stack) < 2: raise MetadataDecodeError("REDUCE underflow")
                args, fn = stack.pop(), stack.pop()
                stack.append(_reduce(fn, args)); _push_node(nodes)
            elif name == "NEWOBJ":
                if len(stack) < 2: raise MetadataDecodeError("NEWOBJ underflow")
                args, cls = stack.pop(), stack.pop()
                if not isinstance(cls, _Global) or type(args) is not tuple:
                    raise MetadataDecodeError("NEWOBJ class/args rejected")
                proxy = _PROXY_GLOBALS.get((cls.module, cls.name))
                if proxy is not None and not args:
                    stack.append(proxy()); _push_node(nodes)
                elif cls.module in ("pathlib", "pathlib._local") and cls.name in ("PosixPath", "PurePosixPath"):
                    if len(args) > 64 or any(type(x) is not str or len(x.encode("utf-8")) > 255 or "\x00" in x for x in args):
                        raise MetadataDecodeError("path proxy args invalid")
                    stack.append(_PathProxy(tuple(args))); _push_node(nodes)
                else: raise MetadataDecodeError("NEWOBJ target rejected")
            elif name == "BUILD":
                if len(stack) < 2 or not isinstance(stack[-2], _Proxy): raise MetadataDecodeError("BUILD target rejected")
                target, state = stack[-2], stack[-1]
                target.set_state(state); stack.pop(); _push_node(nodes)
            else:
                raise MetadataDecodeError("pickle opcode rejected: " + name)
            if len(stack) > MAX_NODES: raise MetadataDecodeError("pickle stack depth/count exceeds cap")
    except MetadataDecodeError:
        raise
    except Exception as exc:
        raise MetadataDecodeError("malformed or unsupported protocol-4 metadata") from exc
    if not stopped:
        raise MetadataDecodeError("pickle STOP missing")
    root = stack[0]
    _has_cycle_or_depth(root)
    return root

def _validate_planner_tree(value, depth=0, budget=None):
    if budget is None: budget = [0]
    budget[0] += 1
    if budget[0] > MAX_NODES or depth > MAX_DEPTH:
        raise MetadataDecodeError("planner_data node/depth budget exceeded")
    if type(value) in (type(None), bool, int, float, str, bytes):
        return
    if type(value) in (tuple, list):
        if len(value) > MAX_CONTAINER_ITEMS: raise MetadataDecodeError("planner_data sequence too large")
        for item in value: _validate_planner_tree(item, depth + 1, budget)
        return
    if type(value) is dict:
        if len(value) > MAX_CONTAINER_ITEMS: raise MetadataDecodeError("planner_data mapping too large")
        for key, item in value.items():
            if type(key) is not str: raise MetadataDecodeError("planner_data key must be text")
            _validate_planner_tree(item, depth + 1, budget)
        return
    raise MetadataDecodeError("planner_data contains unsupported proxy/object")

def decode_metadata(raw):
    """Return normalized geometry and storage rows; no raw framework objects escape."""
    try:
        root = _run_vm(raw)
        if not isinstance(root, _Metadata): raise MetadataDecodeError("root is not DCP Metadata")
        md = root.need()
        _validate_planner_tree(md.get("planner_data"))
        raw_state = md["state_dict_metadata"]
        raw_rows = md.get("storage_data") or {}
        state = {}
        for key, value in raw_state.items():
            if type(key) is not str or not key or len(key.encode("utf-8")) > 4096:
                raise MetadataDecodeError("state FQN invalid")
            if isinstance(value, _BytesStorageMetadata):
                value.need(); state[key] = BytesMetadataView()
            elif isinstance(value, _TensorStorageMetadata):
                v = value.need(); prop = v["properties"].need()
                size = v["size"].values
                chunks = []
                for chunk in v["chunks"]:
                    c = chunk.need()
                    offsets, sizes = c["offsets"].values, c["sizes"].values
                    if len(offsets) != len(size) or len(sizes) != len(size):
                        raise MetadataDecodeError("chunk/global tensor rank mismatch")
                    if any(off + dim > whole for off, dim, whole in zip(offsets, sizes, size)):
                        raise MetadataDecodeError("tensor chunk exceeds global shape")
                    chunks.append(ChunkView(offsets, sizes))
                state[key] = TensorMetadataView("tensor", prop["dtype"].name, tuple(size), tuple(chunks), prop["layout"].name)
            else:
                raise MetadataDecodeError("state entry type is not supported DCP storage metadata")
        rows = []
        for index, info in raw_rows.items():
            if not isinstance(index, _MetadataIndex) or not isinstance(info, _StorageInfo):
                raise MetadataDecodeError("storage_data entry types unsupported")
            ix, row = index.need(), info.need()
            fqn = ix["fqn"]
            if fqn not in state: raise MetadataDecodeError("storage row references unknown state key")
            off = ix.get("offset")
            index_offset = None if off is None else off.values
            hint = ix.get("index")
            item = state[fqn]
            if isinstance(item, BytesMetadataView):
                if index_offset is not None: raise MetadataDecodeError("bytes storage index has tensor offset")
            else:
                chunk_offsets = tuple(chunk.offsets for chunk in item.chunks)
                if index_offset not in chunk_offsets: raise MetadataDecodeError("storage index offset has no tensor chunk")
                if hint is not None and hint >= len(item.chunks): raise MetadataDecodeError("storage index hint exceeds chunk roster")
            transforms = row.get("transform_descriptors")
            rows.append(StorageRowView(fqn, index_offset, hint,
                row["relative_path"], row["offset"], row["length"],
                None if transforms is None else tuple(transforms)))
        version = md.get("version")
        return MetadataView(dict(state), tuple(rows), version)
    except MetadataDecodeError:
        raise
    except Exception as exc:
        raise MetadataDecodeError("metadata normalization failed closed") from exc

def to_worker_contract(metadata):
    """Adapt normalized rows to legacy worker tuples without importing DCP/Torch."""
    if not isinstance(metadata, MetadataView):
        raise MetadataDecodeError("metadata view required")
    structures = {}
    for key, item in metadata.state.items():
        if isinstance(item, BytesMetadataView):
            structures[key] = ("bytes",)
        elif isinstance(item, TensorMetadataView):
            structures[key] = ("tensor", item.dtype, item.shape)
        else:
            raise MetadataDecodeError("normalized state type invalid")
    rows = [{"fqn": row.fqn, "name": row.relative_path, "offset": row.offset,
             "length": row.length, "index_offset": row.index_offset,
             "index_hint": row.index_hint, "transform_descriptors": row.transform_descriptors}
            for row in metadata.storage_rows]
    return structures, rows

def rows_for_fqn(metadata, fqn):
    """Small normalized lookup API consumed by a worker; row order stays source order."""
    if not isinstance(metadata, MetadataView) or type(fqn) is not str:
        raise MetadataDecodeError("lookup arguments invalid")
    return tuple(row for row in metadata.storage_rows if row.fqn == fqn)
