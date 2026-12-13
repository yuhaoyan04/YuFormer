"""Bounded, non-executing decoder for a narrow torch.save control-record subset.

This module never calls pickle.loads or imports Torch. It parses pickle opcodes
with a tiny whitelist VM and represents tensors as immutable descriptors. It is
not a model/checkpoint loader. NOT_RUN in the source-only review package.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import pickletools
import struct
import zipfile


MAX_ARCHIVE_BYTES = 1_310_720
MAX_ENTRIES = 48
MAX_ENTRY_BYTES = 1_048_576
MAX_TOTAL_UNCOMPRESSED = 1_310_720
MAX_PICKLE_BYTES = 256 * 1024
MAX_SCALAR_OBJECT_BYTES = 16 * 1024
MAX_CONTAINER_ITEMS = 4096
MAX_DEPTH = 48
MAX_RNG_BYTES = 1_048_576


class DecodeError(ValueError):
    pass


@dataclass(frozen=True)
class TensorDescriptor:
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    numel: int
    storage_numel: int
    data_nbytes: int
    value: int | float | None
    payload: bytes | None
    storage_key: str


@dataclass(frozen=True)
class _Global:
    module: str
    name: str


@dataclass(frozen=True)
class _Storage:
    dtype: str
    key: str
    location: str
    numel: int


@dataclass(frozen=True)
class _Mark:
    pass


_MARK = _Mark()
_STORAGE_CLASS_DTYPES = {
    "FloatStorage": ("float32", 4),
    "DoubleStorage": ("float64", 8),
    "LongStorage": ("int64", 8),
    "ByteStorage": ("uint8", 1),
}


def _checked_int(value, label, maximum=(1 << 63) - 1):
    if type(value) is not int or value < 0 or value > maximum:
        raise DecodeError(f"invalid {label}")
    return value


def _safe_tree(value, depth=0, budget=None):
    if budget is None:
        budget = [0]
    if depth > MAX_DEPTH:
        raise DecodeError("object nesting limit exceeded")
    budget[0] += 1
    if budget[0] > MAX_CONTAINER_ITEMS:
        raise DecodeError("object item limit exceeded")
    if value is None or type(value) in (bool, float, str, bytes, TensorDescriptor):
        if type(value) is float and not math.isfinite(value):
            raise DecodeError("non-finite float")
        if type(value) is str and len(value.encode("utf-8")) > MAX_SCALAR_OBJECT_BYTES:
            raise DecodeError("string too large")
        if type(value) is bytes and len(value) > MAX_SCALAR_OBJECT_BYTES:
            raise DecodeError("byte scalar too large")
        return value
    if type(value) is int:
        if value < -(1 << 63) or value > (1 << 64) - 1:
            raise DecodeError("integer outside scalar range")
        return value
    if type(value) in (list, tuple):
        if len(value) > MAX_CONTAINER_ITEMS:
            raise DecodeError("container too large")
        converted = [_safe_tree(item, depth + 1, budget) for item in value]
        return tuple(converted) if type(value) is tuple else converted
    if type(value) is dict:
        if len(value) > MAX_CONTAINER_ITEMS:
            raise DecodeError("container too large")
        result = {}
        for key, item in value.items():
            if type(key) not in (str, int):
                raise DecodeError("unsupported mapping key")
            if type(key) is str and len(key.encode("utf-8")) > 1024:
                raise DecodeError("mapping key too large")
            if key in result:
                raise DecodeError("duplicate mapping key")
            result[key] = _safe_tree(item, depth + 1, budget)
        return result
    raise DecodeError("unsupported object type")


def _persistent(value):
    if type(value) not in (tuple, list) or len(value) != 5:
        raise DecodeError("unsupported persistent id")
    kind, cls, key, location, count = value
    if kind != "storage" or not isinstance(cls, _Global):
        raise DecodeError("unsupported persistent object")
    if cls.module not in ("torch", "torch.storage"):
        raise DecodeError("unsupported storage class module")
    spec = _STORAGE_CLASS_DTYPES.get(cls.name)
    if spec is None:
        raise DecodeError("unsupported storage dtype")
    dtype, _ = spec
    if type(key) is not str or not key or len(key) > 48 or not key.isascii() or not key.isdigit():
        raise DecodeError("invalid storage key")
    if type(location) is not str or location not in ("cpu", "cuda:0", "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7", "meta"):
        raise DecodeError("unsupported storage location tag")
    count = _checked_int(count, "storage element count", MAX_RNG_BYTES)
    return _Storage(dtype, key, location, count)


def _descriptor(args, storages):
    if type(args) is not tuple or len(args) not in (4, 6, 7):
        raise DecodeError("unsupported tensor rebuild arguments")
    storage, offset, shape, stride = args[:4]
    if not isinstance(storage, _Storage):
        raise DecodeError("tensor has no supported storage")
    offset = _checked_int(offset, "storage offset", MAX_RNG_BYTES)
    if type(shape) not in (tuple, list) or type(stride) not in (tuple, list):
        raise DecodeError("shape/stride must be tuples")
    if len(shape) > 8 or len(shape) != len(stride):
        raise DecodeError("unsupported tensor rank")
    shape = tuple(_checked_int(n, "shape dimension", MAX_RNG_BYTES) for n in shape)
    stride = tuple(_checked_int(n, "stride", MAX_RNG_BYTES) for n in stride)
    if len(args) >= 6 and type(args[4]) is not bool:
        raise DecodeError("invalid requires_grad")
    if len(args) == 7 and args[6] not in (None, {}):
        raise DecodeError("unsupported tensor metadata")
    numel = 1
    for dim in shape:
        numel *= dim
        if numel > MAX_RNG_BYTES:
            raise DecodeError("tensor element limit exceeded")
    if not shape:
        numel = 1
    dtype, element_size = storage.dtype, _STORAGE_CLASS_DTYPES[next(
        name for name, spec in _STORAGE_CLASS_DTYPES.items() if spec[0] == storage.dtype
    )][1]
    expected_bytes = storage.numel * element_size
    if expected_bytes > MAX_ENTRY_BYTES:
        raise DecodeError("tensor storage exceeds byte limit")
    if storage.key in storages and storages[storage.key] != storage:
        raise DecodeError("storage key reused with conflicting metadata")
    storages[storage.key] = storage
    if dtype in ("float32", "float64", "int64"):
        if numel != 1 or len(shape) not in (0, 1) or (shape and shape != (1,)):
            raise DecodeError("only scalar float32/float64/int64 tensors are supported")
        if stride not in ((), (1,)):
            raise DecodeError("scalar tensor must be contiguous")
    elif dtype == "uint8":
        if len(shape) != 1 or len(stride) != 1 or stride[0] != 1:
            raise DecodeError("RNG uint8 tensor must be contiguous and one-dimensional")
        if numel > MAX_RNG_BYTES:
            raise DecodeError("RNG vector exceeds byte limit")
    max_index = offset
    for dim, step in zip(shape, stride):
        if dim:
            max_index += (dim - 1) * step
    if max_index >= storage.numel:
        raise DecodeError("tensor view exceeds backing storage")
    return TensorDescriptor(dtype, shape, stride, offset, numel, storage.numel,
                            expected_bytes, None, None, storage.key)


def _parse_pickle(data):
    if not data or len(data) > MAX_PICKLE_BYTES:
        raise DecodeError("data.pkl size outside limit")
    stack, memo, storages = [], {}, {}
    next_memo = 0
    stopped = False

    def pop_mark():
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] is _MARK:
                vals = stack[i + 1:]
                del stack[i:]
                return vals
        raise DecodeError("pickle MARK missing")

    try:
        for opcode, arg, _pos in pickletools.genops(data):
            name = opcode.name
            if name in ("PROTO", "FRAME"):
                if name == "PROTO" and arg not in (2, 3, 4, 5):
                    raise DecodeError("unsupported pickle protocol")
                continue
            if name == "STOP":
                if _pos + 1 != len(data):
                    raise DecodeError("trailing bytes after pickle STOP")
                if len(stack) != 1:
                    raise DecodeError("invalid pickle final stack")
                stopped = True
                result = stack.pop()
                break
            if name == "MARK": stack.append(_MARK)
            elif name == "NONE": stack.append(None)
            elif name == "NEWTRUE": stack.append(True)
            elif name == "NEWFALSE": stack.append(False)
            elif name in ("BININT", "BININT1", "BININT2", "LONG1", "LONG4"):
                if type(arg) is not int: raise DecodeError("invalid integer opcode")
                stack.append(arg)
            elif name == "BINFLOAT":
                if not math.isfinite(arg): raise DecodeError("non-finite float")
                stack.append(arg)
            elif name in ("BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE", "STRING"):
                if type(arg) is not str or len(arg.encode("utf-8")) > MAX_SCALAR_OBJECT_BYTES:
                    raise DecodeError("invalid/oversized pickle string")
                stack.append(arg)
            elif name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"):
                if type(arg) is not bytes or len(arg) > MAX_SCALAR_OBJECT_BYTES:
                    raise DecodeError("invalid/oversized pickle bytes")
                stack.append(arg)
            elif name == "EMPTY_LIST": stack.append([])
            elif name == "EMPTY_DICT": stack.append({})
            elif name == "EMPTY_TUPLE": stack.append(())
            elif name == "LIST": stack.append(list(pop_mark()))
            elif name == "TUPLE": stack.append(tuple(pop_mark()))
            elif name == "TUPLE1": stack.append((stack.pop(),))
            elif name == "TUPLE2":
                b, a = stack.pop(), stack.pop(); stack.append((a, b))
            elif name == "TUPLE3":
                c, b, a = stack.pop(), stack.pop(), stack.pop(); stack.append((a, b, c))
            elif name == "APPEND":
                item, target = stack.pop(), stack[-1]
                if type(target) is not list or len(target) >= MAX_CONTAINER_ITEMS:
                    raise DecodeError("invalid/oversized APPEND")
                target.append(item)
            elif name == "APPENDS":
                vals, target = pop_mark(), stack[-1]
                if type(target) is not list or len(target) + len(vals) > MAX_CONTAINER_ITEMS:
                    raise DecodeError("invalid/oversized APPENDS")
                target.extend(vals)
            elif name == "DICT":
                vals = pop_mark()
                if len(vals) % 2 or len(vals) // 2 > MAX_CONTAINER_ITEMS:
                    raise DecodeError("invalid DICT")
                d = {}
                for k, v in zip(vals[::2], vals[1::2]):
                    if type(k) not in (str, int) or k in d: raise DecodeError("invalid/duplicate key")
                    d[k] = v
                stack.append(d)
            elif name == "SETITEM":
                v, k, d = stack.pop(), stack.pop(), stack[-1]
                if type(d) is not dict or type(k) not in (str, int) or k in d:
                    raise DecodeError("invalid SETITEM")
                d[k] = v
            elif name == "SETITEMS":
                vals, d = pop_mark(), stack[-1]
                if type(d) is not dict or len(vals) % 2 or len(d) + len(vals) // 2 > MAX_CONTAINER_ITEMS:
                    raise DecodeError("invalid SETITEMS")
                for k, v in zip(vals[::2], vals[1::2]):
                    if type(k) not in (str, int) or k in d: raise DecodeError("invalid/duplicate key")
                    d[k] = v
            elif name == "GLOBAL":
                module, qualname = arg.split(" ", 1)
                stack.append(_Global(module, qualname))
            elif name == "STACK_GLOBAL":
                qualname, module = stack.pop(), stack.pop()
                if type(module) is not str or type(qualname) is not str: raise DecodeError("invalid STACK_GLOBAL")
                stack.append(_Global(module, qualname))
            elif name == "BINPERSID":
                stack.append(_persistent(stack.pop()))
            elif name == "REDUCE":
                args, fn = stack.pop(), stack.pop()
                if not isinstance(fn, _Global) or type(args) is not tuple:
                    raise DecodeError("unsupported REDUCE")
                if fn.module in ("torch._utils", "torch._utils._rebuild_tensor") and fn.name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
                    stack.append(_descriptor(args, storages))
                elif fn.module == "collections" and fn.name == "OrderedDict" and args in ((), ([],)):
                    stack.append({})
                else:
                    raise DecodeError("unapproved REDUCE global")
            elif name == "BUILD":
                raise DecodeError("BUILD is not supported")
            elif name in ("BINPUT", "LONG_BINPUT", "PUT", "MEMOIZE"):
                if name == "MEMOIZE": idx = next_memo
                else: idx = arg
                if idx in memo or idx > MAX_CONTAINER_ITEMS * 8: raise DecodeError("invalid memo index")
                memo[idx] = stack[-1]
                if name == "MEMOIZE": next_memo += 1
            elif name in ("BINGET", "LONG_BINGET", "GET"):
                if arg not in memo: raise DecodeError("unknown memo reference")
                stack.append(memo[arg])
            elif name == "POP": stack.pop()
            elif name == "POP_MARK": pop_mark()
            elif name == "DUP": stack.append(stack[-1])
            else:
                raise DecodeError(f"unsupported pickle opcode {name}")
            if len(stack) > MAX_CONTAINER_ITEMS + 32:
                raise DecodeError("pickle stack limit exceeded")
    except DecodeError:
        raise
    except Exception as exc:
        raise DecodeError("malformed or unsupported pickle stream") from exc
    if not stopped:
        raise DecodeError("pickle STOP missing")
    return _safe_tree(result), storages


def decode_torch_save_control(blob: bytes):
    """Decode a narrowly bounded torch.save ZIP record without executing pickle.

    Supported output: JSON-like scalar/list/dict trees and tensor descriptors
    for scalar float32/float64/int64 or contiguous uint8 vectors (RNG only).
    Returned descriptor payloads are bounded raw bytes; no NumPy/Torch arrays
    are built. Unknown archive/pickle/storage features fail closed.
    """
    if type(blob) is not bytes or len(blob) > MAX_ARCHIVE_BYTES:
        raise DecodeError("archive input must be bounded bytes")
    try:
        zf = zipfile.ZipFile(io.BytesIO(blob), "r")
        infos = zf.infolist()
    except Exception as exc:
        raise DecodeError("invalid ZIP archive") from exc
    if not infos or len(infos) > MAX_ENTRIES:
        raise DecodeError("ZIP entry count outside limit")
    prefix = None
    names, payloads, total = set(), {}, 0
    allowed_leaf = {"data.pkl", "byteorder", ".format_version", ".storage_alignment", "version", ".data/serialization_id"}
    for info in infos:
        name = info.filename
        if name in names or info.is_dir() or info.flag_bits & 1:
            raise DecodeError("duplicate, directory, or encrypted ZIP member")
        names.add(name)
        parts = name.split("/")
        if len(parts) < 2 or parts[0] in ("", ".", "..") or any(x in ("", ".", "..") for x in parts):
            raise DecodeError("unexpected ZIP path")
        this_prefix = parts[0]
        leaf = "/".join(parts[1:])
        if prefix is None: prefix = this_prefix
        if this_prefix != prefix:
            raise DecodeError("mixed ZIP roots")
        is_storage = len(parts) == 3 and parts[1] == "data" and parts[2].isascii() and parts[2].isdigit()
        if leaf not in allowed_leaf and not is_storage:
            raise DecodeError("unexpected ZIP member")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise DecodeError("unsupported ZIP compression")
        if info.file_size > MAX_ENTRY_BYTES or info.compress_size > MAX_ENTRY_BYTES:
            raise DecodeError("ZIP entry exceeds byte budget")
        total += info.file_size
        if total > MAX_TOTAL_UNCOMPRESSED:
            raise DecodeError("ZIP total uncompressed size exceeds budget")
        # Read only after central-directory size checks; ZipExtFile verifies CRC at EOF.
        try:
            with zf.open(info, "r") as member:
                raw = member.read(info.file_size + 1)
                if len(raw) == info.file_size and member.read(1):
                    raise DecodeError("ZIP member expands beyond declared size")
        except DecodeError:
            raise
        except Exception as exc:
            raise DecodeError("ZIP member CRC/read failure") from exc
        if len(raw) != info.file_size:
            raise DecodeError("ZIP member size mismatch")
        payloads[leaf] = raw
    if "data.pkl" not in payloads or ".format_version" not in payloads:
        raise DecodeError("missing torch ZIP control records")
    if payloads[".format_version"] not in (b"1", b"2"):
        raise DecodeError("unsupported torch ZIP format version")
    if payloads.get("version") != b"3\n":
        raise DecodeError("missing or unsupported torch serialization version")
    if ".storage_alignment" in payloads:
        a = payloads[".storage_alignment"]
        if not a.isdigit() or len(a) > 8 or int(a) <= 0 or int(a) > 4096:
            raise DecodeError("invalid storage alignment")
    if payloads.get("byteorder") != b"little":
        raise DecodeError("missing or unsupported byteorder record")
    if ".data/serialization_id" in payloads and len(payloads[".data/serialization_id"]) > 128:
        raise DecodeError("serialization id too large")
    tree, storages = _parse_pickle(payloads["data.pkl"])
    for key, storage in storages.items():
        leaf = f"data/{key}"
        raw = payloads.get(leaf)
        if raw is None:
            raise DecodeError("referenced tensor storage missing")
        elem_size = next(size for _name, (dtype, size) in _STORAGE_CLASS_DTYPES.items() if dtype == storage.dtype)
        if len(raw) != storage.numel * elem_size:
            raise DecodeError("storage byte length mismatch")
    expected = {f"data/{key}" for key in storages}
    actual = {name for name in payloads if name.startswith("data/")}
    if expected != actual:
        raise DecodeError("unreferenced or missing storage entry")
    return _attach_payloads(tree, payloads, storages)


def _attach_payloads(value, payloads, storages):
    if isinstance(value, TensorDescriptor):
        # Descriptors have already passed shape/offset/length checks.
        key = value.storage_key
        if key not in storages or storages[key].dtype != value.dtype or storages[key].numel != value.storage_numel:
            raise DecodeError("tensor storage association missing")
        raw = payloads[f"data/{key}"]
        if value.dtype == "uint8":
            return TensorDescriptor(value.dtype, value.shape, value.stride, value.storage_offset,
                                    value.numel, value.storage_numel, value.data_nbytes, None, raw, value.storage_key)
        fmt = {"float32": "<f", "float64": "<d", "int64": "<q"}[value.dtype]
        val = struct.unpack(fmt, raw[value.storage_offset * struct.calcsize(fmt):
                                     (value.storage_offset + 1) * struct.calcsize(fmt)])[0]
        if type(val) is float and not math.isfinite(val):
            raise DecodeError("non-finite tensor scalar")
        return TensorDescriptor(value.dtype, value.shape, value.stride, value.storage_offset,
                                value.numel, value.storage_numel, value.data_nbytes, val, None, value.storage_key)
    if type(value) is list: return [_attach_payloads(x, payloads, storages) for x in value]
    if type(value) is tuple: return tuple(_attach_payloads(x, payloads, storages) for x in value)
    if type(value) is dict: return {k: _attach_payloads(v, payloads, storages) for k, v in value.items()}
    return value
