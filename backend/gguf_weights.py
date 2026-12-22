"""Read a .gguf model file as an ordinary state dict.

The container (header, tensor table, quantized blocks) is read with the `gguf` package, whose reference dequantizer covers every quant
type it defines. `load` widens every tensor to bf16 (right for small files and anything that needs plain tensors). `load(..., packed=True)`
keeps the quantized weights of the common types as their bytes, read straight from the file, plus a `<name>.gguf_type`
marker: `quant.install_quantized` turns those into layers that unpack a weight only while it is used, so the model stays
the size of the file. Types it cannot unpack in torch are widened as before.
"""

import os
import warnings
from pathlib import Path

import torch

MAGIC = b"GGUF"
STRIP = ("model.diffusion_model.", "diffusion_model.")        # the names some converters put in front
WIDE = torch.bfloat16
SHAPE_KEY = "comfy.gguf.orig_shape."                      # ComfyUI-GGUF's converters store a tensor's real shape here when the file lists it flat
KEEP_F32 = 2 ** 26                                       # a float32 tensor up to this many values stays float32 (tables, norms, small heads)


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
        if isinstance(exc, IndexError) or "reshape" in str(exc) or "larger dtype" in str(exc):          # the weights its header lists are not all there
            from .weights import UnfinishedFile
            raise UnfinishedFile(f"{Path(path).name} is cut short (an unfinished download?).") from None
        raise GGUFError(f"{Path(path).name} cannot be read as a GGUF file ({exc}).") from None


def _key(name: str) -> str:
    for p in STRIP:
        if name.startswith(p):
            name = name[len(p):]
            break
    return name


def _shape(tensor):
    return tuple(int(d) for d in reversed(tensor.shape))      # GGUF lists dimensions the other way round


def _orig_shape(reader, name):
    """The shape a converter recorded for this tensor, or None. Some files list tensors flat (a 1-D `adaln_t_table` of 8200 values)."""
    try:
        field = reader.get_field(SHAPE_KEY + str(name))
        if field is None:
            return None
        return tuple(int(field.parts[i][0]) for i in field.data)
    except Exception:                                     # noqa: BLE001 -- a note that cannot be read is no note
        return None


def _shape_of(reader, tensor):
    flat = _shape(tensor)
    told = _orig_shape(reader, tensor.name)
    if told:
        count = 1
        for d in told:
            count *= d
        have = 1
        for d in flat:
            have *= d
        if count == have:
            return told
    return flat


def header(path):
    """(tensors, metadata) in the shape `weights.header` gives: {key: {"dtype", "shape", "data_offsets"}}. Reads no weights."""
    _, reader = _reader(path)
    tensors = {_key(str(t.name)): {"dtype": "BF16", "shape": list(_shape_of(reader, t)), "data_offsets": [0, 0]} for t in reader.tensors}
    return tensors, {"format": "gguf"}


def kind_name(kind) -> str:
    return str(getattr(kind, "name", kind))


def load(path, prefix: str = "", keys=None, packed: bool = False) -> dict:
    """Every tensor under `prefix` (prefix removed), widened to bf16, or only the named keys.
    With `packed`, 2-D quantized weights of the types in `gguf_dequant.LAYOUT` stay as bytes (see the module note)."""
    from . import gguf_dequant
    gguf, reader = _reader(path)
    wanted = None if keys is None else {prefix + k for k in keys}
    out = {}
    for tensor in reader.tensors:
        key = _key(str(tensor.name))
        if not key.startswith(prefix) or (wanted is not None and key not in wanted):
            continue
        kind = tensor.tensor_type
        if packed and key.endswith(".weight") and kind_name(kind) in gguf_dequant.LAYOUT and len(tensor.shape) == 2:       # only a layer's weight stays packed: a bare table such as adaln_basis is widened
            rows = int(tensor.shape[1])
            with warnings.catch_warnings():                              # the file's map is read only; nothing writes to it
                warnings.simplefilter("ignore")
                data = torch.from_numpy(tensor.data).reshape(rows, -1)   # a view on the file's own memory map
            out[key[len(prefix):]] = data
            out[key[len(prefix):].rsplit(".", 1)[0] + ".gguf_type"] = torch.tensor(int(kind))
            continue
        if kind in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
            data = tensor.data
        else:
            try:
                data = gguf.quants.dequantize(tensor.data, kind)
            except (NotImplementedError, ValueError) as exc:
                raise GGUFError(f"{Path(path).name}: {tensor.name} uses a storage type this build cannot widen, or is damaged ({exc}).") from None
        t = torch.from_numpy(data.copy()) if kind != gguf.GGMLQuantizationType.BF16 else torch.from_numpy(data.copy()).view(torch.bfloat16)
        shape = _shape_of(reader, tensor)
        if shape and t.numel() != int(torch.tensor(shape).prod()):
            raise GGUFError(f"{Path(path).name}: {tensor.name} holds {t.numel()} values but its header says {shape} (a damaged file?).")
        if shape:
            t = t.reshape(shape)
        if t.dtype == torch.float32 and not (kind == gguf.GGMLQuantizationType.F32 and t.numel() <= KEEP_F32):      # a float32 table stays exact; a widened quant is bf16
            t = t.to(WIDE)
        out[key[len(prefix):]] = t
    return out


def logical_view(state: dict) -> dict:
    """The same state dict with each packed weight shown as an empty bf16 tensor of its real shape, so code that reads shapes
    (model configuration from a file) sees the model and not the bytes. Other entries are returned as they are."""
    import gguf
    from . import gguf_dequant
    out = {}
    for key, value in state.items():
        layer = key[: -len(".weight")] if key.endswith(".weight") else None
        marker = state.get(f"{layer}.gguf_type") if layer else None
        if marker is not None:
            name = kind_name(gguf.GGMLQuantizationType(int(marker)))
            per, size = gguf_dequant.LAYOUT[name]
            out[key] = torch.empty(value.shape[0], per * (value.shape[1] // size), dtype=WIDE, device="meta")
        elif not key.endswith(".gguf_type"):
            out[key] = value
    return out
