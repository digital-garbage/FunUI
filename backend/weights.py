"""Reading model files: the header first, the tensors only when asked.

A file is checked before it is trusted. The header says which tensors it holds
and their shapes, so a file in the wrong slot (an audio VAE where a video VAE
belongs, a text encoder missing half its keys) is refused by name before a
single weight is read, instead of running with nothing and making noise.
"""

import hashlib
import json
import os
import struct
import threading
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch

_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _name, _attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
    if hasattr(torch, _attr):
        _DTYPES[_name] = getattr(torch, _attr)

MAX_HEADER = 100 * 1024 * 1024


class WeightsError(ValueError):
    """A model file FunUI will not use, with the reason."""


def header(path) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """(tensors, metadata) from a .safetensors header. Reads only the header."""
    path = Path(path)
    from . import gguf_weights
    if gguf_weights.is_gguf(path):
        try:
            return gguf_weights.header(path)
        except gguf_weights.GGUFError as exc:
            raise WeightsError(str(exc)) from None
    try:
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise WeightsError(f"{path.name} is too short to be a safetensors file.")
            (size,) = struct.unpack("<Q", raw)
            if size <= 0 or size > MAX_HEADER:
                raise WeightsError(f"{path.name} does not have a readable safetensors header.")
            body = f.read(size)
    except OSError as exc:
        raise WeightsError(f"{path.name} cannot be read: {exc.strerror or exc}.") from None
    try:
        parsed = json.loads(body)
    except ValueError:
        raise WeightsError(f"{path.name} does not have a readable safetensors header.") from None
    if not isinstance(parsed, dict):
        raise WeightsError(f"{path.name} does not have a readable safetensors header.")
    meta = parsed.pop("__metadata__", None) or {}
    try:
        end = 8 + size + max((int(t["data_offsets"][1]) for t in parsed.values()), default=0)
        for t in parsed.values():
            list(t["shape"]), str(t["dtype"])
    except (TypeError, KeyError, IndexError, ValueError):
        raise WeightsError(f"{path.name} has a damaged safetensors header.") from None
    if os.path.getsize(path) < end:
        raise WeightsError(f"{path.name} is cut short (an unfinished download?).")
    return parsed, meta


def require(path, tensors: Dict[str, dict], prefix: str, expected: Dict[str, Iterable[int]], what: str) -> None:
    """Refuse the file unless every expected key under `prefix` is there with its shape."""
    missing, wrong = [], []
    for key, shape in expected.items():
        entry = tensors.get(prefix + key)
        if entry is None:
            missing.append(key)
        elif list(entry["shape"]) != list(shape):
            wrong.append(f"{key} is {entry['shape']}, expected {list(shape)}")
    name = Path(path).name
    if missing:
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        raise WeightsError(f"{name} is not a complete {what}: it lacks {', '.join(missing[:3])}{more}.")
    if wrong:
        raise WeightsError(f"{name} does not fit as a {what}: {wrong[0]}.")


def load(path, prefix: str = "", keys: Optional[Iterable[str]] = None, dtype: Optional[torch.dtype] = None,
         device: str = "cpu") -> Dict[str, torch.Tensor]:
    """Tensors under `prefix`, with the prefix removed. Only the named keys when `keys` is given."""
    from . import gguf_weights
    if gguf_weights.is_gguf(path):
        out = gguf_weights.load(path, prefix, keys)
        return {k: v.to(dtype) if dtype is not None and v.is_floating_point() else v for k, v in out.items()}
    from safetensors import safe_open
    out = {}
    wanted = None if keys is None else {prefix + k for k in keys}
    with safe_open(str(path), framework="pt", device=device) as f:
        for key in f.keys():
            if not key.startswith(prefix) or (wanted is not None and key not in wanted):
                continue
            tensor = f.get_tensor(key)
            if dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            out[key[len(prefix):]] = tensor
    return out


_warm_started: set = set()
_WARM_CHUNK, _WARM_THREADS = 64 << 20, 4


def _available_memory() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def warm(path) -> bool:
    """Start reading a file front to back in a few threads, so the system keeps it in memory before the first tensor is needed.
    A memory-mapped file otherwise comes in page by page the first time, which on a network disk is several times slower than one
    long read. Only where the file fits in the free memory with room to spare; the reads change nothing. -> whether a read started."""
    path = str(path)
    if path in _warm_started or not hasattr(os, "pread"):
        return False
    try:
        size = os.stat(path).st_size
    except OSError:
        return False
    if size < _WARM_CHUNK or size * 5 > _available_memory() * 3:          # small anyway, or it would push other things out
        return False
    _warm_started.add(path)
    nxt, lock = [0], threading.Lock()

    def run():
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            while True:
                with lock:
                    at, nxt[0] = nxt[0], nxt[0] + _WARM_CHUNK
                if at >= size:
                    return
                os.pread(fd, _WARM_CHUNK, at)
        except OSError:
            return
        finally:
            os.close(fd)
    for i in range(_WARM_THREADS):
        threading.Thread(target=run, daemon=True, name=f"funui-warm-{i}").start()
    return True


def mapped(path, prefix: str = "", packed: bool = False) -> Dict[str, torch.Tensor]:
    """Tensors under `prefix` that read straight from the file (memory-mapped), never copied in.

    A model bigger than the machine's memory can still run: the system keeps the parts in use
    and drops the rest, reading them again from disk when needed. The map is private, so
    nothing is ever written back to the file.
    """
    import mmap
    from . import gguf_weights
    if gguf_weights.is_gguf(path):
        return gguf_weights.load(path, prefix, packed=packed)       # packed: quantized weights stay as bytes (denoisers)
    tensors, _ = header(path)
    warm(path)
    with open(path, "rb") as f:
        start = 8 + int.from_bytes(f.read(8), "little")
        size = os.fstat(f.fileno()).st_size
        if not size:
            raise WeightsError(f"{path} is empty.")
        mm = None
        if hasattr(mmap, "MAP_NORESERVE"):
            # private and writable, without reserving memory for copies that never happen: a
            # file bigger than the machine's memory maps fine, and a stray write stays private
            try:
                mm = mmap.mmap(f.fileno(), 0, flags=mmap.MAP_PRIVATE | mmap.MAP_NORESERVE,
                               prot=mmap.PROT_READ | mmap.PROT_WRITE)
            except OSError:
                mm = None                     # strict memory accounting refuses it: read only then
        if mm is None:
            # Windows reserves page-file room for a whole copy-on-write view, so a big model
            # would not map at all; read-only it is, and nothing in FunUI writes into weights
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    out = {}
    for key, info in tensors.items():
        if not key.startswith(prefix):
            continue
        dtype = _DTYPES.get(info["dtype"])
        if dtype is None:
            raise WeightsError(f"{path}: {key} has the type {info['dtype']}, which FunUI cannot read.")
        a, b = info["data_offsets"]
        shape = info["shape"]
        count = 1
        for n in shape:
            count *= n
        if b - a != count * dtype.itemsize or a < 0 or start + b > size:
            raise WeightsError(f"{path}: {key} does not fit its place in the file (a damaged file?).")
        if a == b:
            out[key[len(prefix):]] = torch.empty(shape, dtype=dtype)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # torch warns about a read-only buffer (Windows)
            flat = torch.frombuffer(mm, dtype=torch.uint8, count=b - a, offset=start + a)
        out[key[len(prefix):]] = flat.view(dtype).reshape(shape)
    return out


_hash_lock = threading.Lock()


def sha256(path, cache_file: Optional[Path] = None) -> str:
    """The file's sha256, computed once and remembered by size and modification time."""
    path = Path(path)
    stat = path.stat()
    stamp = f"{stat.st_size}:{stat.st_mtime_ns}"
    cache: Dict[str, dict] = {}
    if cache_file is not None:
        with _hash_lock:
            try:
                cache = json.loads(cache_file.read_text())
                if not isinstance(cache, dict):
                    cache = {}
            except (OSError, ValueError):
                cache = {}
        hit = cache.get(str(path.resolve()))
        if isinstance(hit, dict) and hit.get("stamp") == stamp and isinstance(hit.get("sha256"), str):
            return hit["sha256"]
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    if cache_file is not None:
        with _hash_lock:
            try:
                fresh = json.loads(cache_file.read_text())
                cache = fresh if isinstance(fresh, dict) else {}
            except (OSError, ValueError):
                pass
            cache[str(path.resolve())] = {"stamp": stamp, "sha256": value}
            tmp = cache_file.with_name(cache_file.name + ".tmp")
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, cache_file)
    return value


def assign(module: torch.nn.Module, state: Dict[str, torch.Tensor], what: str) -> None:
    """Put weights into a built module. Every parameter and buffer must be filled, and nothing may be left over."""
    own = dict(module.state_dict())
    missing = [k for k in own if k not in state]
    extra = [k for k in state if k not in own]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {', '.join(missing[:3])}" + (f" and {len(missing) - 3} more" if len(missing) > 3 else ""))
        if extra:
            parts.append(f"unexpected {', '.join(extra[:3])}" + (f" and {len(extra) - 3} more" if len(extra) > 3 else ""))
        raise WeightsError(f"The {what} weights do not match the model: {'; '.join(parts)}.")
    for key, value in own.items():
        if list(value.shape) != list(state[key].shape):
            raise WeightsError(f"The {what} weight {key} is {list(state[key].shape)}, expected {list(value.shape)}.")
    module.load_state_dict({k: state[k].to(own[k].dtype) for k in own}, strict=True)


def keys_under(tensors: Dict[str, dict], prefix: str) -> List[str]:
    return [k[len(prefix):] for k in tensors if k.startswith(prefix)]
