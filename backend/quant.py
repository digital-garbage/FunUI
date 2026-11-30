"""Quantized weights as model files ship them, run without ComfyUI.

int8 with rotation ("int8_tensorwise", convrot): each Linear weight W was rotated
in groups by a Hadamard matrix H (so no single weight is a lone outlier) and stored
as int8 rows with one scale each: R = W @ H^T ~ q * scale. Instead of undoing the
rotation on the weight every call, the input is rotated (x @ H, per group), which
gives the same result for a fraction of the work: x W^T = (x H) R^T.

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


class Int8RotLinear(nn.Module):
    """A Linear whose weight is int8 with per-row scales, rotated in groups (or not, when group is 0)."""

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
        dtype = x.dtype if x.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        if x.device.type == "cpu":
            dtype = torch.float32                       # half-precision matmuls on a CPU are slow and lossy
        xr = self.rotate(x.to(dtype))
        y = F.linear(xr, self.weight.to(dtype)) * self.weight_scale.reshape(-1).to(dtype)
        if self.bias is not None:
            y = y + self.bias.to(dtype)
        return y.to(x.dtype)

    def dequantized(self) -> torch.Tensor:
        """The weight in the original basis (for checks; the forward never builds it)."""
        r = self.weight.float() * self.weight_scale
        if not self.group:
            return r
        o, i = r.shape
        return (r.reshape(o, i // self.group, self.group) @ hadamard(self.group).T).reshape(o, i)


def _parent(model: nn.Module, path: str):
    *head, last = path.split(".")
    for piece in head:
        model = getattr(model, piece)
    return model, last


def install_quantized(model: nn.Module, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Swap every Linear the state dict says is quantized for its quantized twin.

    Returns the state dict to load strictly: the `comfy_quant` tags are read and dropped.
    A format FunUI does not know is refused by name, never run as plain weights.
    """
    out = dict(state)
    for key in [k for k in state if k.endswith(".comfy_quant")]:
        layer = key[: -len(".comfy_quant")]
        tag = read_tag(out.pop(key))
        fmt = tag.get("format")
        parent, name = _parent(model, layer)
        old = getattr(parent, name)
        if not isinstance(old, nn.Linear):
            raise ValueError(f"{layer} is quantized but is not a Linear layer in the model.")
        if fmt == "int8_tensorwise":
            group = int(tag.get("convrot_groupsize", 256)) if tag.get("convrot") else 0
            new = Int8RotLinear(old.in_features, old.out_features, old.bias is not None, group,
                                bias_dtype=old.bias.dtype if old.bias is not None else torch.float32)
            scale = out.get(f"{layer}.weight_scale")
            if scale is not None and scale.ndim == 0:
                out[f"{layer}.weight_scale"] = scale.reshape(1, 1).expand(old.out_features, 1).clone()
        else:
            raise ValueError(f"{layer} uses the weight format {fmt!r}, which this FunUI does not run yet.")
        setattr(parent, name, new)
    return out
