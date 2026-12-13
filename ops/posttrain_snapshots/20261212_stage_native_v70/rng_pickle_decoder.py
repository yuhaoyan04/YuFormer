"""Fail-closed pure-stdlib RNG pickle parser draft; not qualified or integrated.

No framework imports, tensor/storage allocation, torch.load, or generic pickle
fallback are used. The frozen synthetic fixtures are structural test inputs only;
they have not been unpickled or used to qualify this implementation here.
"""
from __future__ import annotations

import io
import math
import pickle
import pickletools
import resource
import struct
from dataclasses import dataclass

MAX_OUTER_BYTES = 1 << 20
MAX_STORAGE_BYTES = 256 << 10
MAX_NESTED_TOTAL = 1 << 20
MAX_OPS = 50_000
MAX_MEMO = 50_000
MAX_NODES = 50_000
MAX_DEPTH = 64
MAX_ADDRESS_SPACE = 128 << 20
TORCH_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C

class RngFormatError(ValueError):
    pass

class RngFormatGap(RngFormatError):
    pass

@dataclass(frozen=True)
class _StorageType:
    name: str

@dataclass(frozen=True)
class StorageBytes:
    data: bytes

@dataclass(frozen=True)
class TensorBytes:
    data: bytes
    dtype: str = "uint8"
    shape: tuple = (0,)

@dataclass
class _PendingStorage:
    key: str
    count: int

@dataclass
class _DTypeProxy:
    code: str
    state: object = None

    def __setstate__(self, state):
        if state not in ((3, "<", None, None, None, -1, -1, 0),
                         (3, "=", None, None, None, -1, -1, 0)):
            raise RngFormatGap("unsupported NumPy dtype BUILD state")
        self.state = state

@dataclass
class _ArrayProxy:
    dtype: object = None
    data: bytes = b""
    shape: tuple = ()

    def __setstate__(self, state):
        if (not isinstance(state, tuple) or len(state) != 5
                or state[0] != 1 or type(state[0]) is not int
                or type(state[1]) is not tuple or len(state[1]) != 1
                or type(state[1][0]) is not int or not 1 <= state[1][0] <= 624
                or not isinstance(state[2], _DTypeProxy)
                or state[2].code not in ("u4", "<u4", "=u4")
                or state[2].state is None or state[3] is not False
                or type(state[4]) is not bytes or len(state[4]) != state[1][0] * 4):
            raise RngFormatGap("unsupported NumPy uint32 array BUILD state")
        self.dtype, self.shape, self.data = state[2], state[1], state[4]

class _NumpyArrayType: pass

class _Budget:
    def __init__(self):
        self.nested_calls = 0
        self.nested_bytes = 0

    def reserve(self, data):
        if type(data) is not bytes or len(data) > MAX_STORAGE_BYTES:
            raise RngFormatError("nested Torch storage bytes exceed cap")
        if self.nested_calls >= 16 or self.nested_bytes + len(data) > MAX_NESTED_TOTAL:
            raise RngFormatError("nested storage count/aggregate cap exceeded")
        self.nested_calls += 1
        self.nested_bytes += len(data)

# Only ordinary data-building pickle opcodes are accepted. GLOBAL/REDUCE/BUILD
# are structurally allowed because find_class maps only the wrappers below.
_ALLOWED_OPS = frozenset({
    "PROTO", "FRAME", "STOP", "MARK", "POP", "POP_MARK", "DUP",
    "NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2",
    "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "STRING", "BINSTRING",
    "SHORT_BINSTRING", "BINBYTES", "SHORT_BINBYTES", "BINBYTES8",
    "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8",
    "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
    "EMPTY_LIST", "APPEND", "APPENDS", "EMPTY_DICT", "SETITEM", "SETITEMS",
    "EMPTY_SET", "ADDITEMS", "FROZENSET", "GLOBAL", "STACK_GLOBAL", "REDUCE",
    "BUILD", "BINPUT", "LONG_BINPUT", "MEMOIZE", "BINGET", "LONG_BINGET",
    "BINPERSID",
})

def _scan(raw, *, allow_torch_magic=False):
    if type(raw) is not bytes or len(raw) > MAX_OUTER_BYTES:
        raise RngFormatError("pickle bytes exceed hard cap")
    count = 0
    stop_end = None
    try:
        for op, arg, pos in pickletools.genops(raw):
            count += 1
            if count > MAX_OPS or op.name not in _ALLOWED_OPS:
                raise RngFormatError("pickle opcode/count rejected")
            if op.name == "PROTO" and arg not in (2, 4):
                raise RngFormatError("pickle protocol is outside fixture-pinned versions")
            if op.name in ("BINPUT", "LONG_BINPUT", "BINGET", "LONG_BINGET"):
                if type(arg) is not int or not 0 <= arg < MAX_MEMO:
                    raise RngFormatError("pickle memo index exceeds cap")
            if (op.name in ("LONG", "LONG1", "LONG4") and type(arg) is int
                    and arg.bit_length() > 64
                    and not (allow_torch_magic and arg == TORCH_LEGACY_MAGIC)):
                raise RngFormatError("pickle integer exceeds scalar cap")
            if op.name == "FRAME" and (type(arg) is not int or arg > len(raw)):
                raise RngFormatError("pickle frame length exceeds input")
            if op.name == "STOP":
                stop_end = pos + 1
                break
    except RngFormatError:
        raise
    except Exception as exc:
        raise RngFormatError("malformed pickle opcode stream") from exc
    if stop_end is None:
        raise RngFormatError("pickle STOP opcode missing")
    return stop_end


def _scan_complete(raw):
    end = _scan(raw)
    if end != len(raw):
        raise RngFormatError("trailing bytes after pickle STOP")
    return end


def _require_process_as_cap():
    """Require the caller to launch this parser under a hard 128 MiB limit."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    except (AttributeError, OSError) as exc:
        raise RngFormatGap("address-space limit cannot be verified") from exc
    infinity = resource.RLIM_INFINITY
    if (soft == infinity or hard == infinity or soft > MAX_ADDRESS_SPACE
            or hard > MAX_ADDRESS_SPACE):
        raise RngFormatGap("decoder process must start with RLIMIT_AS <= 128 MiB")


def _numpy_dtype(code, align=False, copy=False):
    if code not in ("u4", "<u4", "=u4") or align is not False or copy is not True:
        raise RngFormatGap("unsupported NumPy dtype constructor")
    return _DTypeProxy(code)


def _numpy_reconstruct(array_type, shape, version):
    if array_type is not _NumpyArrayType or shape != (0,) or version != b"b":
        raise RngFormatGap("unsupported NumPy ndarray constructor")
    return _ArrayProxy()


def _empty_ordered_dict(*args):
    if args:
        raise RngFormatError("only empty OrderedDict hooks are admitted")
    return {}


def _take_pickle(raw, offset, *, budget=None, persistent=False, allow_torch_magic=False):
    tail = raw[offset:]
    if not tail:
        raise RngFormatError("missing pickle stream")
    _scan(tail, allow_torch_magic=allow_torch_magic)
    stop = None
    for op, _arg, pos in pickletools.genops(tail):
        if op.name == "STOP":
            stop = pos + 1
            break
    if stop is None:
        raise RngFormatError("unterminated pickle stream")
    chunk = tail[:stop]
    loader = _SafeUnpickler(io.BytesIO(chunk), budget=budget, allow_persistent=persistent)
    result = loader.load()
    if loader.stream.read(1):
        raise RngFormatError("pickle parser did not consume exact segment")
    return result, offset + stop

class _SafeUnpickler(pickle.Unpickler):
    def __init__(self, stream, *, budget=None, allow_persistent=False):
        super().__init__(stream)
        self.stream = stream
        self.budget = budget or _Budget()
        self.allow_persistent = allow_persistent

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda raw: _parse_legacy_storage(raw, self.budget)
        if module == "torch" and name == "ByteStorage":
            return _StorageType("ByteStorage")
        if module == "collections" and name == "OrderedDict":
            return _empty_ordered_dict
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return _numpy_reconstruct
        if module == "numpy" and name == "ndarray":
            return _NumpyArrayType
        if module == "numpy" and name == "dtype":
            return _numpy_dtype
        raise RngFormatError("unknown pickle global rejected")

    def persistent_load(self, pid):
        if not self.allow_persistent:
            raise RngFormatError("outer persistent id rejected")
        if (not isinstance(pid, tuple) or len(pid) != 6 or pid[0] != "storage"
                or not isinstance(pid[1], _StorageType) or pid[1].name != "ByteStorage"
                or type(pid[2]) is not str or not pid[2]
                or pid[3] != "cpu" or type(pid[4]) is not int
                or not 1 <= pid[4] <= MAX_STORAGE_BYTES or pid[5] is not None):
            raise RngFormatGap("unsupported legacy storage persistent id")
        return _PendingStorage(pid[2], pid[4])


def _parse_legacy_storage(raw, budget):
    """Parse the bounded legacy torch.save(Storage) form used by __reduce__.

    PyTorch storage.py's __reduce__ calls torch.save(...,
    _use_new_zipfile_serialization=False); the resulting three pickle headers,
    persistent storage ID, key list and size-prefixed raw tail are parsed here.
    """
    budget.reserve(raw)
    if raw.startswith(b"PK\x03\x04"):
        raise RngFormatGap("zip-format nested storage is not implemented")
    offset = 0
    magic, offset = _take_pickle(raw, offset, allow_torch_magic=True)
    version, offset = _take_pickle(raw, offset)
    system, offset = _take_pickle(raw, offset)
    if magic != TORCH_LEGACY_MAGIC or version != 1001:
        raise RngFormatGap("legacy Torch header mismatch")
    if (not isinstance(system, dict) or set(system) != {"protocol_version", "little_endian", "type_sizes"}
            or system.get("protocol_version") != 1001 or system.get("little_endian") is not True
            or system.get("type_sizes") != {"short": 2, "int": 4, "long": 4}):
        raise RngFormatGap("unsupported legacy Torch system header")
    obj, offset = _take_pickle(raw, offset, budget=budget, persistent=True)
    keys, offset = _take_pickle(raw, offset)
    if (not isinstance(obj, _PendingStorage) or type(keys) is not list or keys != [obj.key]
            or obj.count > MAX_STORAGE_BYTES):
        raise RngFormatGap("legacy storage object/key roster mismatch")
    # The storage writer's file form carries an eight-byte element count before
    # the raw bytes. This parser is restricted to one uint8 ByteStorage.
    if len(raw) - offset < 8:
        raise RngFormatError("legacy storage size header truncated")
    count = struct.unpack_from("<Q", raw, offset)[0]
    offset += 8
    if count != obj.count or count > MAX_STORAGE_BYTES or len(raw) - offset != count:
        raise RngFormatError("legacy storage declared/actual lengths mismatch")
    return StorageBytes(raw[offset:])


def _rebuild_tensor(storage, offset, size, stride, requires_grad, hooks, metadata=None):
    if (not isinstance(storage, StorageBytes) or type(offset) is not int or offset != 0
            or type(size) is not tuple or len(size) != 1 or type(size[0]) is not int
            or size[0] != len(storage.data) or not 1 <= size[0] <= MAX_STORAGE_BYTES
            or type(stride) is not tuple or stride != (1,)
            or requires_grad is not False or hooks not in ({}, None) or metadata not in (None, {})):
        raise RngFormatGap("tensor geometry/metadata rejected")
    return TensorBytes(storage.data, "uint8", size)


def _walk(value, *, depth=0, seen=None, count=None):
    if seen is None: seen=set()
    if count is None: count=[0]
    count[0]+=1
    if count[0]>MAX_NODES or depth>MAX_DEPTH:
        raise RngFormatError("decoded object graph exceeds node/depth cap")
    if isinstance(value, (list, tuple, dict, _ArrayProxy)):
        ident=id(value)
        if ident in seen: raise RngFormatError("cyclic pickle object graph rejected")
        seen.add(ident)
        values = list(value.items()) if isinstance(value, dict) else (list(value) if not isinstance(value,_ArrayProxy) else [value.dtype, value.data, value.shape])
        for child in values:
            _walk(child,depth=depth+1,seen=seen,count=count)
        seen.remove(ident)
    return count[0]


def decode_rng_payload(raw, expected_world=8):
    if type(expected_world) is not int or not 1 <= expected_world <= 8:
        raise RngFormatError("expected world size must be in 1..8")
    _require_process_as_cap()
    _scan_complete(raw)
    budget=_Budget()
    stream=io.BytesIO(raw)
    unpickler=_SafeUnpickler(stream,budget=budget)
    payload=unpickler.load()
    if stream.read(1): raise RngFormatError("trailing payload bytes")
    _walk(payload)
    if (type(payload) is not dict or set(payload)!={"world_size","states"}
            or type(payload["world_size"]) is not int or payload["world_size"]!=expected_world
            or type(payload["states"]) is not list or len(payload["states"])!=expected_world):
        raise RngFormatGap("RNG top-level schema mismatch")
    roles={"python","numpy","torch_cpu","torch_cuda"}
    for rank,state in enumerate(payload["states"]):
        if type(state) is not dict or set(state)!=roles:
            raise RngFormatGap("RNG role roster mismatch")
        py=state["python"]
        if (type(py) is not tuple or len(py)!=3 or type(py[0]) is not int or py[0] not in (2,3)
                or type(py[1]) is not tuple or not 1<=len(py[1])<=4096
                or any(type(x) is not int or not 0<=x<=0xffffffff for x in py[1])
                or (py[2] is not None and (type(py[2]) is not float or not math.isfinite(py[2])))):
            raise RngFormatGap("Python RNG state schema mismatch")
        npstate=state["numpy"]
        if (type(npstate) is not tuple or len(npstate)!=5 or npstate[0]!="MT19937"
                or not isinstance(npstate[1],_ArrayProxy) or npstate[1].shape!=(624,)
                or type(npstate[2]) is not int or not 0<=npstate[2]<=624
                or type(npstate[3]) is not int or npstate[3] not in (0,1)
                or type(npstate[4]) is not float or not math.isfinite(npstate[4])):
            raise RngFormatGap("NumPy MT19937 state schema mismatch")
        if not isinstance(state["torch_cpu"],TensorBytes):
            raise RngFormatGap("Torch CPU RNG descriptor missing")
        cuda=state["torch_cuda"]
        if cuda is not None and not isinstance(cuda,TensorBytes):
            raise RngFormatGap("Torch CUDA RNG descriptor unsupported")
    return payload


def decode_standalone_descriptor(raw):
    """Decode only a single bounded tensor/ndarray descriptor fixture."""
    _require_process_as_cap()
    _scan_complete(raw)
    budget = _Budget()
    stream = io.BytesIO(raw)
    value = _SafeUnpickler(stream, budget=budget).load()
    if stream.read(1):
        raise RngFormatError("trailing bytes after standalone descriptor")
    _walk(value)
    if isinstance(value, TensorBytes):
        if not 1 <= len(value.data) <= MAX_STORAGE_BYTES:
            raise RngFormatError("standalone tensor byte count outside cap")
        return value
    if isinstance(value, _ArrayProxy):
        return value
    raise RngFormatGap("standalone pickle is not an admitted descriptor")


def summarize_rng_payload(payload):
    """Return bounded descriptor metadata without exposing tensor bytes."""
    import hashlib
    import json
    if type(payload) is not dict or "states" not in payload:
        raise RngFormatError("validated RNG payload required")
    result = {"world_size": payload["world_size"], "states": []}
    for state in payload["states"]:
        py = state["python"]
        words_json = json.dumps(py[1], separators=(",", ":"), ensure_ascii=True).encode("ascii")
        np_array = state["numpy"][1]
        entry = {
            "python": {"version": py[0], "word_count": len(py[1]),
                       "gaussian": py[2],
                       "words_canonical_sha256": hashlib.sha256(words_json).hexdigest()},
            "numpy": {"algorithm": state["numpy"][0], "dtype": "uint32",
                      "shape": list(np_array.shape), "position": state["numpy"][2],
                      "has_gauss": state["numpy"][3],
                      "cached_gaussian": state["numpy"][4],
                      "raw_bytes_sha256": hashlib.sha256(np_array.data).hexdigest()},
            "torch_cpu": {"dtype": "uint8", "shape": list(state["torch_cpu"].shape),
                          "raw_bytes_sha256": hashlib.sha256(state["torch_cpu"].data).hexdigest()},
            "torch_cuda": None if state["torch_cuda"] is None else {
                "dtype": "uint8", "shape": list(state["torch_cuda"].shape),
                "raw_bytes_sha256": hashlib.sha256(state["torch_cuda"].data).hexdigest()},
        }
        result["states"].append(entry)
    return result
