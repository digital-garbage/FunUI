"""Quantized weights as model files ship them, run without ComfyUI.

int8 with rotation ("int8_tensorwise", convrot): each Linear weight W was rotated
in groups by a Hadamard matrix H (so no single weight is a lone outlier) and stored
as int8 rows with one scale each: R = W @ H^T ~ q * scale. Instead of undoing the
rotation on the weight every call, the input is rotated (x @ H, per group), which
gives the same result for a fraction of the work: x W^T = (x H) R^T.

nvfp4: 4-bit floats (E2M1), two per byte, high nibble first, in blocks of 16 along
each row. Each block has an fp8 (E4M3) scale, stored in the cuBLAS tiled layout, and
the tensor has one float scale on top. An optional `pre_quant_scale` (AWQ smoothing)
multiplies the input first. Without a 4-bit matrix unit the weight is unpacked to
floats per call ("full precision matrix mult"), which is also what the file asks for.

int8 embeddings: rows of int8 with one scale per row; only the looked-up rows are
turned back into floats.

Formats follow comfy-kitchen (Apache-2.0), whose eager reference functions the
tests compare against.
"""

import json
import math
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

_HADAMARD: Dict[tuple, torch.Tensor] = {}


def hadamard(size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """The normalised regular Hadamard matrix of a power-of-4 size (symmetric and its own inverse)."""
    key = (size, str(device), dtype)
    if key not in _HADAMARD:
        if size < 4 or size & (size - 1) or math.log(size, 4) % 1:
            raise ValueError(f"A rotation group must be a power of 4, not {size}.")
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        _HADAMARD[key] = (h / math.sqrt(size)).to(device=device, dtype=dtype)
    return _HADAMARD[key]


def read_tag(raw: torch.Tensor) -> dict:
    """The JSON a quantized layer carries in its `comfy_quant` tensor."""
    return json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))


def quantize_rows(x: torch.Tensor):
    """int8 per row with a scale each (the input side of an int8 x int8 product)."""
    scale = (x.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp(min=1e-30)
    safe = scale.to(x.dtype)
    safe = torch.where(safe == 0, torch.full_like(safe, torch.finfo(x.dtype).tiny), safe)
    return (x / safe).round_().clamp_(-128.0, 127.0).to(torch.int8), scale


def int8_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [M, K] int8 @ b [K, N] int8 -> int32, exact. Pads to the shapes the int8 kernels accept."""
    m, k = a.shape
    n = b.shape[1]
    if a.is_cuda and m < 32:
        a = torch.cat([a, a.new_zeros(32 - m, k)])
    if k % 8:
        a = torch.cat([a, a.new_zeros(a.shape[0], 8 - k % 8)], 1)
        b = torch.cat([b, b.new_zeros(8 - k % 8, n)])
    if n % 8:
        b = torch.cat([b, b.new_zeros(b.shape[0], 8 - n % 8)], 1)
    return torch._int_mm(a, b)[:m, :n]


class Int8RotLinear(nn.Module):
    """A Linear whose weight is int8 with per-row scales, rotated in groups (or not, when group is 0).

    By default it runs as ComfyUI does: the (rotated) input is also cut to int8 per row and the
    product is an exact int8 x int8 one, rescaled after. `exact_input = True` keeps the input in
    float instead (slower on a GPU, a hair closer to the original weights, but not what v5 did).
    """

    exact_input = False

    def __init__(self, in_features: int, out_features: int, bias: bool, group: int = 256,
                 bias_dtype=torch.float32, device=None):
        super().__init__()
        self.in_features, self.out_features, self.group = in_features, out_features, group
        if group and in_features % group:
            raise ValueError(f"{in_features} input features do not split into groups of {group}.")
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False) if bias else None

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        if not self.group:
            return x
        shape = x.shape
        h = hadamard(self.group, x.device, x.dtype)
        return (x.reshape(-1, shape[-1] // self.group, self.group) @ h).reshape(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.exact_input:
            dtype = torch.float32 if x.device.type == "cpu" or x.dtype not in (torch.bfloat16, torch.float16) else x.dtype
            xr = self.rotate(x.to(dtype))
            y = F.linear(xr, self.weight.to(dtype)) * self.weight_scale.reshape(-1).to(dtype)
            if self.bias is not None:
                y = y + self.bias.to(dtype)
            return y.to(x.dtype)
        shape = x.shape
        xr = self.rotate(x).reshape(-1, shape[-1])
        q, row_scale = quantize_rows(xr)
        acc = int8_matmul(q, self.weight.t().contiguous() if self.weight.device.type != "cpu" else self.weight.t())
        m, n = acc.shape
        wscale = self.weight_scale.reshape(1, -1).float()
        y = torch.empty(m, n, dtype=x.dtype, device=x.device)
        step = max(1, min(m, (256 << 20) // max(1, n * 4)))   # rescale in slices, never a full float copy
        for i in range(0, m, step):
            y[i:i + step] = (acc[i:i + step].float() * (row_scale[i:i + step] * wscale)).to(x.dtype)
        del acc
        if self.bias is not None:
            y += self.bias.to(dtype=y.dtype).reshape(1, -1)
        return y.reshape(*shape[:-1], self.out_features)

    def dequantized(self) -> torch.Tensor:
        """The weight in the original basis (for checks; the forward never builds it)."""
        r = self.weight.float() * self.weight_scale
        if not self.group:
            return r
        o, i = r.shape
        return (r.reshape(o, i // self.group, self.group) @ hadamard(self.group).T).reshape(o, i)


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


_PAIRS: Dict[tuple, torch.Tensor] = {}


def _pair_table(dtype, device) -> torch.Tensor:
    """Each byte's two 4-bit values (high nibble first), so unpacking is one lookup per byte."""
    key = (dtype, str(device))
    if key not in _PAIRS:
        lut = torch.tensor(E2M1, dtype=dtype)
        byte = torch.arange(256)
        _PAIRS[key] = torch.stack([lut[byte >> 4], lut[byte & 0x0F]], dim=-1).to(device)
    return _PAIRS[key]


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def unblock_scales(blocked: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Undo the cuBLAS tiled layout (128-row by 4-column tiles) of block scales."""
    rb, cb = _ceil(rows, 128), _ceil(cols, 4)
    x = blocked.reshape(-1, 32, 16).reshape(-1, 32, 4, 4).transpose(1, 2)
    x = x.reshape(rb, cb, 4, 32, 4).reshape(rb, cb, 128, 4).permute(0, 2, 1, 3)
    return x.reshape(rb * 128, cb * 4)[:rows, :cols]


def dequantize_nvfp4(packed: torch.Tensor, tensor_scale: torch.Tensor, block_scales: torch.Tensor,
                     dtype=torch.float32) -> torch.Tensor:
    rows, half = packed.shape
    cols = half * 2
    vals = _pair_table(dtype, packed.device)[packed.int()].reshape(rows, cols // 16, 16)
    scale = unblock_scales(block_scales, rows, cols // 16).to(dtype) * tensor_scale.to(dtype)
    return (vals * scale.unsqueeze(-1)).reshape(rows, cols)


class NVFP4Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool, smoothing: bool,
                 bias_dtype=torch.float32, device=None):
        super().__init__()
        if in_features % 16:
            raise ValueError(f"{in_features} input features do not split into blocks of 16.")
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=device))
        rows, cols = _ceil(out_features, 128) * 128, _ceil(in_features // 16, 4) * 4
        self.register_buffer("weight_scale", torch.empty(rows, cols, dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("weight_scale_2", torch.empty((), dtype=torch.float32, device=device))
        self.pre_quant_scale = (nn.Parameter(torch.empty(in_features, dtype=torch.bfloat16, device=device),
                                             requires_grad=False) if smoothing else None)
        self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False) if bias else None

    def dequantized(self, dtype=torch.float32) -> torch.Tensor:
        return dequantize_nvfp4(self.weight, self.weight_scale_2, self.weight_scale, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = torch.float32 if x.device.type == "cpu" or x.dtype not in (torch.bfloat16, torch.float16) else x.dtype
        h = x.to(dtype)
        if self.pre_quant_scale is not None:
            h = h * self.pre_quant_scale.to(dtype)
        y = F.linear(h, self.dequantized(dtype), None if self.bias is None else self.bias.to(dtype))
        return y.to(x.dtype)


class Int8Embedding(nn.Module):
    def __init__(self, num: int, dim: int, device=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num, dim
        self.register_buffer("weight", torch.empty(num, dim, dtype=torch.int8, device=device))
        self.register_buffer("weight_scale", torch.empty(num, 1, dtype=torch.float32, device=device))

    def forward(self, ids: torch.Tensor, out_dtype=None) -> torch.Tensor:
        out = F.embedding(ids, self.weight).float() * F.embedding(ids, self.weight_scale)
        return out.to(out_dtype or torch.float32)


def _parent(model: nn.Module, path: str):
    *head, last = path.split(".")
    for piece in head:
        model = getattr(model, piece)
    return model, last


def install_quantized(model: nn.Module, state: Dict[str, torch.Tensor], device=None,
                      full_precision: bool = False) -> Dict[str, torch.Tensor]:
    """Swap every Linear the state dict says is quantized for its quantized twin.

    `full_precision` keeps the inputs of int8 layers in float (the weights are still read as int8), as ComfyUI
    runs its text encoders; the default cuts inputs to int8 too, as it runs a denoiser.

    Returns the state dict to load strictly: the `comfy_quant` tags are read and dropped.
    A format FunUI does not know is refused by name, never run as plain weights. New layers are made on
    `device` (default: where the old one was, so a model built on the meta device stays empty until loaded).
    """
    out = dict(state)
    for key in [k for k in state if k.endswith(".comfy_quant")]:
        layer = key[: -len(".comfy_quant")]
        tag = read_tag(out.pop(key))
        tag = {**(tag.get("params") or {}), **tag}           # some files nest the options under "params"
        fmt = tag.get("format")
        parent, name = _parent(model, layer)
        old = getattr(parent, name)
        where = device if device is not None else next(iter(old.parameters()), torch.empty(0)).device
        if isinstance(old, nn.Embedding) and fmt == "int8_tensorwise" and not tag.get("convrot"):
            new = Int8Embedding(old.num_embeddings, old.embedding_dim, device=where)
            _row_scale(out, layer, old.num_embeddings)
        elif isinstance(old, nn.Embedding):
            raise ValueError(f"{layer} is an embedding stored as {fmt!r}{' with rotation' if tag.get('convrot') else ''}, "
                             "which this FunUI does not read yet.")
        elif not isinstance(old, nn.Linear):
            raise ValueError(f"{layer} is quantized but is not a Linear layer in the model.")
        elif fmt == "int8_tensorwise":
            group = int(tag.get("convrot_groupsize", 256)) if tag.get("convrot") else 0
            new = Int8RotLinear(old.in_features, old.out_features, old.bias is not None, group,
                                bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device=where)
            new.exact_input = full_precision
            _row_scale(out, layer, old.out_features)
        elif fmt == "nvfp4":
            new = NVFP4Linear(old.in_features, old.out_features, old.bias is not None,
                              f"{layer}.pre_quant_scale" in out,
                              bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device=where)
            out.pop(f"{layer}.input_scale", None)            # only used by 4-bit matrix units
            if f"{layer}.weight_scale_2" in out:
                out[f"{layer}.weight_scale_2"] = out[f"{layer}.weight_scale_2"].reshape(())
        else:
            raise ValueError(f"{layer} uses the weight format {fmt!r}, which this FunUI does not run yet.")
        setattr(parent, name, new)
    return out


def _row_scale(out: Dict[str, torch.Tensor], layer: str, rows: int) -> None:
    scale = out.get(f"{layer}.weight_scale")
    if scale is not None and scale.numel() == 1:
        out[f"{layer}.weight_scale"] = scale.reshape(1, 1).float().expand(rows, 1).clone()
    elif scale is not None:
        out[f"{layer}.weight_scale"] = scale.reshape(rows, 1)
