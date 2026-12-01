"""Read a .gguf model file as an ordinary state dict.

The container (header, tensor table, quantized blocks) is read with the `gguf` package, whose reference dequantizer covers every quant
type it defines. Every tensor is widened at load: the file loads and runs, at the size of its wide weights (the memory saving of a
quantized file is not kept).
"""

import os
from pathlib import Path

import torch

MAGIC = b"GGUF"
STRIP = ("model.diffusion_model.", "diffusion_model.")        # the names some converters put in front
WIDE = torch.bfloat16


class GGUFError(ValueError):
    """A .gguf file FunUI will not use, with the reason."""


def is_gguf(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return False


def _reader(path):
    try:
        import gguf
    except ImportError:
        raise GGUFError(f"{Path(path).name} is a GGUF file and the `gguf` package is not installed on this backend.") from None
    try:
        return gguf, gguf.GGUFReader(str(path))
    except Exception as exc:                                  # noqa: BLE001 -- anything the package refuses is a damaged file here
        raise GGUFError(f"{Path(path).name} cannot be read as a GGUF file ({exc}).") from None


def _key(name: str) -> str:
    for p in STRIP:
        if name.startswith(p):
            return name[len(p):]
    return name


def _shape(tensor):
    return tuple(int(d) for d in reversed(tensor.shape))      # GGUF lists dimensions the other way round


def header(path):
    """(tensors, metadata) in the shape `weights.header` gives: {key: {"dtype", "shape", "data_offsets"}}. Reads no weights."""
    _, reader = _reader(path)
    tensors = {_key(str(t.name)): {"dtype": "BF16", "shape": list(_shape(t)), "data_offsets": [0, 0]} for t in reader.tensors}
    return tensors, {"format": "gguf"}


def load(path, prefix: str = "", keys=None) -> dict:
    """Every tensor under `prefix` (prefix removed), widened to bf16, or only the named keys."""
    gguf, reader = _reader(path)
    wanted = None if keys is None else {prefix + k for k in keys}
    out = {}
    for tensor in reader.tensors:
        key = _key(str(tensor.name))
        if not key.startswith(prefix) or (wanted is not None and key not in wanted):
            continue
        kind = tensor.tensor_type
        if kind in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
            data = tensor.data
        else:
            try:
                data = gguf.quants.dequantize(tensor.data, kind)
            except (NotImplementedError, ValueError) as exc:
                raise GGUFError(f"{Path(path).name}: {tensor.name} uses a storage type this build cannot widen, or is damaged ({exc}).") from None
        t = torch.from_numpy(data.copy()) if kind != gguf.GGMLQuantizationType.BF16 else torch.from_numpy(data.copy()).view(torch.bfloat16)
        shape = _shape(tensor)
        if shape and t.numel() != int(torch.tensor(shape).prod()):
            raise GGUFError(f"{Path(path).name}: {tensor.name} holds {t.numel()} values but its header says {shape} (a damaged file?).")
        if shape:
            t = t.reshape(shape)
        if t.dtype == torch.float32:
            t = t.to(WIDE)
        out[key[len(prefix):]] = t
    return out
