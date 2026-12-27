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

mxfp8: fp8 (E4M3) weights in blocks of 32 along each row, each block with a power-of-two scale (E8M0),
stored in the cuBLAS tiled layout. On a Blackwell card (compute 10.0 and up) the input is cut the same way
and the product runs on the FP8 tensor cores (torch scaled_mm, block-wise 1x32); elsewhere both sides are
turned back into floats first, which gives the same numbers, slowly. FunUI can also make these weights from
an ordinary file at load (`to_mxfp8`), as v5 did following NVIDIA's Sol-H3 recipe.

w3a8 to w6a8: the rotated int8 weight of above cut to 3, 4, 5 or 6 bits a value: levels, a scale for every group of 16 along a row, and one
scale per row. Unpacked to int8 once where the card has the room for that, at every call where it has not.

int8 embeddings: rows of int8 with one scale per row; only the looked-up rows are
turned back into floats.

Formats follow comfy-kitchen (Apache-2.0), whose eager reference functions the
tests compare against.
"""

import copy
import functools
import json
import math
import re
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
    return (x.float() / scale).round_().clamp_(-128.0, 127.0).to(torch.int8), scale           # cut and rescaled with the same full-precision scale: small rows keep their detail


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


class _Through(torch.autograd.Function):
    """The layer's own product, with the gradient of the weight it stands for. A stored format cuts the input to whole numbers or to float8,
    and nothing flows back through that cut; seen from outside the layer is still a plain Linear, so the backward pass is that Linear's."""

    @staticmethod
    def forward(ctx, x, layer, run):
        held = [(name, t) for name, t in layer._buffers.items() if t is not None]
        ctx.names, ctx.layer = [name for name, _ in held], layer
        # saved this way a checkpointed block lets go of them after its forward; a weight last moved during a generation is copied, autograd keeps no other
        ctx.save_for_backward(*[t.clone() if t.is_inference() else t for _, t in held])
        return run(layer, x)

    @staticmethod
    def backward(ctx, grad):
        layer = copy.copy(ctx.layer)                  # the layer may have moved off the card since: its weight as it was in the forward
        layer.__dict__["_buffers"] = dict(zip(ctx.names, ctx.saved_tensors))
        weight = layer.dequantized()
        return F.linear(grad.to(weight.dtype), weight.t()).to(grad.dtype), None, None


def _trainable(run):
    """A stored layer's `forward` that a backward pass can run through (LoRA training); outside training it is the forward itself."""
    @functools.wraps(run)
    def forward(self, x):
        if x.requires_grad and torch.is_grad_enabled():
            return _Through.apply(x, self, run)
        return run(self, x)
    return forward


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
        self.draft = None                       # an NVFP4Linear of the same weight (original basis), used only inside draft_stage

    def add_fp4_draft(self, device=None) -> None:
        """An fp4 copy of this layer's weight, no rotation and no helper part: the cheapest product, used only in a draft stage.
        `device`: where the copy is worked out (the GPU: on a CPU it takes minutes per model), not where it stays."""
        home = self.weight.device
        w = self.dequantized(device if device is not None else home)
        packed, blocks, tensor_scale = quantize_nvfp4(w)
        del w
        draft = NVFP4Linear(self.in_features, self.out_features, False, False, device="meta")
        draft.weight, draft.weight_scale, draft.weight_scale_2 = packed.to(home), blocks.to(home), tensor_scale.to(home)
        self.draft = draft

    def _drafted(self, x: torch.Tensor) -> torch.Tensor:
        DRAFT_CALLS[0] += 1
        y = self.draft(x)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.to(x.dtype)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        if not self.group:
            return x
        shape = x.shape
        h = hadamard(self.group, x.device, x.dtype)
        return (x.reshape(-1, shape[-1] // self.group, self.group) @ h).reshape(shape)

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.draft is not None and _DRAFT["on"]:
            return self._drafted(x)
        if self.exact_input:
            _ran(self, "int8 plain")
            dtype = torch.float32 if x.device.type == "cpu" or x.dtype not in (torch.bfloat16, torch.float16) else x.dtype
            xr = self.rotate(x.to(dtype))
            y = F.linear(xr, self.weight.to(dtype)) * self.weight_scale.reshape(-1).to(dtype)
            if self.bias is not None:
                y = y + self.bias.to(dtype)
            return y.to(x.dtype)
        shape = x.shape
        fused = self._fused(x)
        if fused is not None:
            _ran(self, "int8 fused")
            return fused
        if not Int8RotLinear._fused_off:                      # not the reference run of a kernel's own first-call check
            _ran(self, "int8 plain")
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

    def _plain(self, x: torch.Tensor) -> torch.Tensor:
        """The same product through the plain steps below (the reference for the fused kernels' first-call check)."""
        was, Int8RotLinear._fused_off = Int8RotLinear._fused_off, True
        try:
            return self.forward(x)
        finally:
            Int8RotLinear._fused_off = was

    _fused_off = False

    def forward_swiglu(self, h: torch.Tensor) -> torch.Tensor:
        """The layer applied to silu(gate) * up of `h` = [gate | up]: the kitchen's fused kernel folds the activation into the quantizing
        (the activated tensor is never written out); everywhere else the activation is made first, as before."""
        def plain(v):
            gate, up = v.chunk(2, dim=-1)
            return self(F.silu(gate).mul_(up))
        if (self.draft is not None and _DRAFT["on"]) or (Int8RotLinear._fused_off or "int8_swiglu" in _BROKEN or h.device.type != "cuda" or h.dtype not in (torch.bfloat16, torch.float16)
                or self.group not in (0, 256) or not torch.cuda.is_available()):
            return plain(h)
        ck = kitchen()
        if ck is None or not hasattr(ck, "int8_linear"):
            return plain(h)
        try:
            def call(v):
                return ck.int8_linear(v, self.weight, self.weight_scale, None if self.bias is None else self.bias.to(v.dtype),
                                      out_dtype=v.dtype, convrot=bool(self.group), convrot_groupsize=self.group or 256, input_act="swiglu")
            if "int8_swiglu" not in _CHECKED:
                probe = h.reshape(-1, h.shape[-1])[:64]
                got = call(probe).float()
                was, Int8RotLinear._fused_off = Int8RotLinear._fused_off, True
                try:
                    want = plain(probe).float()
                finally:
                    Int8RotLinear._fused_off = was
                if not torch.isfinite(got).all() or (got - want).abs().max() > 0.02 * max(1.0, want.abs().max().item()):
                    _turn_off("int8_swiglu", "its answer differed from the plain steps")
                    return plain(h)
                _CHECKED.add("int8_swiglu")
            got = call(h)
            _ran(self, "int8 fused")
            return got
        except Exception as exc:                                    # noqa: BLE001
            _turn_off("int8_swiglu", f"{type(exc).__name__}: {exc}")
            return plain(h)

    def _fused(self, x: torch.Tensor):
        """comfy-kitchen's fused int8 linear (rotation, row quantizing, the matmul and the rescale in a few kernels: what ComfyUI runs), or None.
        The first call on a card is compared with the plain steps; a kernel that fails or disagrees is turned off for the process."""
        if (Int8RotLinear._fused_off or "int8_linear" in _BROKEN or x.device.type != "cuda" or x.dtype not in (torch.bfloat16, torch.float16)
                or self.group not in (0, 256) or not torch.cuda.is_available()):
            return None
        ck = kitchen()
        if ck is None or not hasattr(ck, "int8_linear"):
            return None
        try:
            def call(v):
                return ck.int8_linear(v, self.weight, self.weight_scale, None if self.bias is None else self.bias.to(v.dtype),
                                      out_dtype=v.dtype, convrot=bool(self.group), convrot_groupsize=self.group or 256)
            if "int8_linear" not in _CHECKED:
                probe = x.reshape(-1, x.shape[-1])[:64]
                got, want = call(probe).float(), self._plain(probe).float()
                if not torch.isfinite(got).all() or (got - want).abs().max() > 0.02 * max(1.0, want.abs().max().item()):
                    _turn_off("int8_linear", "its answer differed from the plain steps")
                    return None
                _CHECKED.add("int8_linear")
            return call(x)
        except Exception as exc:                                    # noqa: BLE001 -- a kernel this card or build cannot run costs speed, not the run
            _turn_off("int8_linear", f"{type(exc).__name__}: {exc}")
            return None

    _original = None                            # (weight, weight_scale, draft buffers) in host memory, while changes are folded in and nobody else holds the originals
    _merged = False

    def merge_low_rank(self, changes, device=None, keep: bool = True) -> None:
        """Fold low-rank changes ([(down [r, in], up [out or rows, r] with its strength in it, rows or None)]) into the int8 weight (and the fp4
        draft, which is made again from the result), so the layer needs no extra work per call. The int8 rounding is done again, so the result is
        close to riding the changes beside the layer, not identical. `keep`: the earlier weights are copied to host memory for `restore_merge`
        (False when the caller holds them, as the memory manager's home copies do)."""
        if getattr(self, "_source", None) is not None:
            self.rebuild(changes, device)                    # made from the file's own weight: no earlier weight is copied or kept
            return
        w = self.dequantized(device)
        for down, up, rows in changes:
            delta = up.to(w.device, torch.float32) @ down.to(w.device, torch.float32)
            if rows is None:
                w += delta
            else:
                w[rows[0]:rows[0] + rows[1]] += delta
        o, i = w.shape
        if self.group:
            w = (w.reshape(o, i // self.group, self.group) @ hadamard(self.group, w.device, torch.float32)).reshape(o, i)
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
        q = (w / scale).round_().clamp_(-128.0, 127.0).to(torch.int8)
        del w
        if keep and self._original is None:
            d = self.draft
            self._original = (self.weight.cpu(), self.weight_scale.cpu(),
                              None if d is None else (d.weight.cpu(), d.weight_scale.cpu(), d.weight_scale_2.cpu()))
        self.weight, self.weight_scale = q.to(self.weight.device), scale.to(self.weight_scale.device)
        self._merged = True
        if self.draft is not None:
            packed, blocks, tensor_scale = quantize_nvfp4(self.dequantized(device))
            home = self.weight.device
            self.draft.weight, self.draft.weight_scale, self.draft.weight_scale_2 = packed.to(home), blocks.to(home), tensor_scale.to(home)

    def build_from_source(self, changes=(), device=None) -> None:
        """The int8 weight made from the file's own weight (`_source`) with the changes folded in, float32 one layer at a time."""
        dev = device if device is not None else self._source.device
        self._built_on = device
        if not changes and isinstance(self._source, PackedWeight):
            q, scale = self._source.unpack(dev)                # the file's own int8 values: nothing is rounded again
        else:
            w = self._source.to(dev, torch.float32, copy=True)               # a copy: the file's weight is never written to
            for down, up, rows in changes:
                delta = up.to(w.device, torch.float32) @ down.to(w.device, torch.float32)
                if rows is None:
                    w += delta
                else:
                    w[rows[0]:rows[0] + rows[1]] += delta
            o, i = w.shape
            if self.group:
                w = (w.reshape(o, i // self.group, self.group) @ hadamard(self.group, w.device, torch.float32)).reshape(o, i)
            scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
            q = (w / scale).round_().clamp_(-128.0, 127.0).to(torch.int8)
            del w
        for name in ("weight", "weight_scale"):
            self._buffers.pop(name, None)
        store = self.__dict__.get("store_on")                # the card, when it is this layer's home: the block is never held in host memory
        self.register_buffer("weight", q.to(store) if store is not None else q.cpu())
        self.register_buffer("weight_scale", scale.to(store) if store is not None else scale.cpu())
        self._merged = bool(changes)
        if self.draft is not None:
            self.draft = None
            self.add_fp4_draft(device)                     # made again from the new weight

    def rebuild(self, changes=(), device=None) -> None:
        """The weight again from the file with other changes (no copy of an earlier weight is ever kept)."""
        self.build_from_source(changes, device)

    def merge_holds(self) -> bool:
        return self._merged

    def put_back(self, weight, weight_scale, draft=None) -> None:
        """The pre-merge tensors (anywhere) back into the layer, on the device it works on."""
        where = self.weight.device
        self.weight, self.weight_scale = weight.to(where), weight_scale.to(where)
        if draft is not None and self.draft is not None:
            self.draft.weight, self.draft.weight_scale, self.draft.weight_scale_2 = (t.to(where) for t in draft)
        self._merged = False

    def restore_merge(self) -> None:
        """The weights as they were before `merge_low_rank` (when it kept them)."""
        if getattr(self, "_source", None) is not None:
            self.rebuild((), self._built_on)
            return
        kept, self._original = self._original, None
        if kept is not None:
            self.put_back(*kept)

    def dequantized(self, device=None) -> torch.Tensor:
        """The weight in the original basis (for checks and conversions; the forward never builds it), worked out on `device`."""
        r = self.weight.to(device).float() * self.weight_scale.to(device).float()
        if not self.group:
            return r
        o, i = r.shape
        return (r.reshape(o, i // self.group, self.group) @ hadamard(self.group, r.device).T).reshape(o, i)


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

    F8_MAX, F4_MAX = 448.0, 6.0

    def _fp4_matmul(self, ck, h: torch.Tensor):
        """The product on the FP4 tensor cores through comfy-kitchen: the input is cut to nvfp4 too (one scale for the tensor, one per 16)."""
        rows = h.shape[0]
        top = h.abs().amax().float()
        scale_a = (top / (self.F8_MAX * self.F4_MAX)).clamp(min=1e-30)
        qa, block_a = ck.quantize_nvfp4(h, scale_a, 0.0, True)
        y = ck.scaled_mm_nvfp4(qa, self.weight, scale_a, self.weight_scale_2, block_a, self.weight_scale,
                               None if self.bias is None else self.bias.to(torch.bfloat16), h.dtype)
        return y[:rows, : self.out_features]

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = torch.float32 if x.device.type == "cpu" or x.dtype not in (torch.bfloat16, torch.float16) else x.dtype
        h = x.to(dtype)
        if self.pre_quant_scale is not None:
            h = h * self.pre_quant_scale.to(dtype)
        ck = _use_kitchen(x.device, "scaled_mm_nvfp4") if dtype != torch.float32 and self.in_features % 16 == 0 else None
        if ck is not None and hasattr(ck, "quantize_nvfp4"):
            shape = h.shape
            flat = h.reshape(-1, shape[-1])
            try:
                y = self._fp4_matmul(ck, flat)
                if "nvfp4-checked" not in _BROKEN:                # the first call is compared with the unpacked weight: a wrong answer turns the fast path off
                    _BROKEN.add("nvfp4-checked")
                    part = flat[: min(64, flat.shape[0])]
                    want = F.linear(part, self.dequantized(dtype), None if self.bias is None else self.bias.to(dtype))
                    err = (y[: part.shape[0]].float() - want.float()).norm() / want.float().norm().clamp(min=1e-12)
                    if not bool(err < 0.2):
                        _BROKEN.discard("nvfp4-checked")
                        _turn_off("scaled_mm_nvfp4", f"it differs from the reference by {float(err):.2f}")
                        return F.linear(h, self.dequantized(dtype), None if self.bias is None else self.bias.to(dtype)).to(x.dtype)
                _ran(self, "fp4 fast")
                return y.reshape(*shape[:-1], self.out_features).to(x.dtype)
            except Exception as exc:                              # noqa: BLE001 -- any failure: the unpacked path, said once
                if "OutOfMemory" in type(exc).__name__:
                    _BROKEN.discard("nvfp4-checked")              # the check did not run: it runs on the next call
                _turn_off("scaled_mm_nvfp4", f"{type(exc).__name__}: {exc}")
        _ran(self, "fp4 unpacked")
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


# --- mxfp8 ---------------------------------------------------------------------------------------------------------

MX_BLOCK = 32
F8_MAX = 448.0
E8M0_BIAS = 127


def block_scales(table: torch.Tensor) -> torch.Tensor:
    """Scales [rows, cols] into the cuBLAS tiled layout (128-row by 4-column tiles), zero padded."""
    rows, cols = table.shape
    rb, cb = _ceil(rows, 128), _ceil(cols, 4)
    padded = table.new_zeros(rb * 128, cb * 4)
    padded[:rows, :cols] = table
    tiles = padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(rb * 128, cb * 4)


def e8m0_to_float(e: torch.Tensor) -> torch.Tensor:
    biased = e.view(torch.uint8).to(torch.int32)
    out = (biased << 23).view(torch.float32)
    return torch.where(biased == 0, torch.zeros_like(out), out)


def quantize_mxfp8(x: torch.Tensor):
    """[M, K] float -> (fp8 data [M', K'], E8M0 scales in the tiled layout), padded to multiples of 32 as
    comfy-kitchen's quantize_mxfp8 does (same rounding: the scale is rounded up to a power of two)."""
    rows, cols = x.shape
    pr, pc = _ceil(rows, 32) * 32, _ceil(cols, 32) * 32
    if (pr, pc) != (rows, cols):
        x = F.pad(x, (0, pc - cols, 0, pr - rows))
    blocks = x.reshape(pr, pc // MX_BLOCK, MX_BLOCK)
    top = blocks.abs().amax(dim=-1)
    need = (top.float() / F8_MAX).clamp(min=2.0 ** -127)
    exp = (torch.ceil(torch.log2(need)).to(torch.int32) + E8M0_BIAS).clamp(0, 254).to(torch.uint8)
    scale = e8m0_to_float(exp)
    zero = top == 0
    scale = torch.where(zero, torch.ones_like(scale), scale)
    data = (blocks.float() / scale.unsqueeze(-1))
    data = torch.where(zero.unsqueeze(-1), torch.zeros_like(data), data).clamp(-F8_MAX, F8_MAX)
    exp = torch.where(zero, torch.zeros_like(exp), exp)
    return data.reshape(pr, pc).to(torch.float8_e4m3fn), block_scales(exp).view(torch.float8_e8m0fnu)


def dequantize_mxfp8(data: torch.Tensor, scales: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    rows, cols = data.shape
    table = e8m0_to_float(unblock_scales(scales.view(torch.uint8), rows, cols // MX_BLOCK))
    return (data.float().reshape(rows, cols // MX_BLOCK, MX_BLOCK) * table.unsqueeze(-1)).reshape(rows, cols).to(dtype)


_KITCHEN = {"mod": None, "tried": False}
_CHECKED: set = set()         # fast paths that passed their first-call check
_BROKEN: set = set()          # fast paths that failed or disagreed with the reference once: they stay off for this process
_TURNED_OFF: Dict[str, str] = {}    # the ones that failed (not the "checked" marks above), with why
DRAFT_CALLS = [0]                   # how many layer calls the fp4 first-stage copy has served since the process started


RAN: Dict[str, set] = {}          # path -> the layers that took it since `ran_reset()`


def ran_reset() -> None:
    RAN.clear()


def _ran(layer, path: str) -> None:
    RAN.setdefault(path, set()).add(id(layer.__dict__.get("counted_as", layer)))       # a packed layer's one-call stand-in counts as the layer


def ran_report() -> str:
    """How many int8 and fp4 layers ran on the fast kernels and how many on a slower path; '' when none ran."""
    said = []
    for kind, fast, slow in (("int8", "int8 fused", "int8 plain"), ("fp4", "fp4 fast", "fp4 unpacked")):
        a, b = len(RAN.get(fast, ())), len(RAN.get(slow, ()))
        if a or b:
            said.append(f"{kind} {a} on the fast kernel" + (f", {b} on the plain path, which is slower" if b else ""))
    return "Layers: " + "; ".join(said) if said else ""


def turned_off_report() -> str:
    """What to say on a run while a fast kernel is off since an earlier failure; '' while all are on."""
    if not _TURNED_OFF:
        return ""
    what = "; ".join(f"{name} ({why[:160]})" for name, why in _TURNED_OFF.items())
    return f"SLOWER than usual: these fast kernels failed earlier and stay off until the backend restarts: {what}"


def draft_report(before: int) -> str:
    """Whether the fp4 first stage did anything in the run that started when DRAFT_CALLS stood at `before`."""
    served = DRAFT_CALLS[0] - before
    if served:
        return f"fp4 first stage used: {served} layer calls ran on the fp4 copy, the full-size steps on the main weights"
    return ("fp4 was NOT used in this run: it only serves the small first stage of Two stages (not with the Steppe upscaler). "
            "Every step ran on the main weights")


def kitchen():
    """comfy-kitchen's fused CUDA kernels (the ones ComfyUI runs), or None where it is not installed."""
    if not _KITCHEN["tried"]:
        _KITCHEN["tried"] = True
        try:
            import comfy_kitchen
            from backend.card_threads import Routed
            _KITCHEN["mod"] = Routed(comfy_kitchen)          # its cuBLASLt handle is per thread, not per card: calls on another card go to that card's thread
        except Exception:                                   # noqa: BLE001 -- not installed, or built for another card
            _KITCHEN["mod"] = None
    return _KITCHEN["mod"]


def _use_kitchen(device, name: str):
    """The kernel module when `name` may be used on `device` (a Blackwell-class card, installed, and not turned off by an earlier failure)."""
    device = torch.device(device)
    if name in _BROKEN or device.type != "cuda" or not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_properties(device).major < 10:
        return None
    ck = kitchen()
    return ck if ck is not None and hasattr(ck, name) else None


def _turn_off(name: str, why: str) -> None:
    import logging
    if "OutOfMemory" in why or "out of memory" in why.lower():
        # a full card is a passing state, not a bad kernel: this call goes the plain way, the next one tries the fast kernel again
        logging.getLogger("funui.quant").warning("%s: the card was full, this call uses the plain path (%s)", name, why[:200])
        return
    _BROKEN.add(name)
    _TURNED_OFF[name] = why
    logging.getLogger("funui.quant").warning("%s turned off until the backend restarts, the plain path is used instead (%s)", name, why)


def mxfp8_fast(device) -> bool:
    """True where the FP8 tensor cores take block-scaled matmuls: NVIDIA compute 10.0+ and torch with scaled_mm."""
    device = torch.device(device)
    return (device.type == "cuda" and hasattr(F, "scaled_mm") and torch.cuda.is_available()
            and torch.cuda.get_device_properties(device).major >= 10)


class MXFP8Linear(nn.Module):
    """A Linear whose weight is mxfp8 (padded to multiples of 32). The input is cut to mxfp8 too, as ComfyUI does."""

    def __init__(self, in_features: int, out_features: int, bias: bool, bias_dtype=torch.float32,
                 out_dtype=torch.bfloat16, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        pr, pc = _ceil(out_features, 32) * 32, _ceil(in_features, 32) * 32
        self.register_buffer("weight", torch.empty(pr, pc, dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("weight_scale", torch.empty(_ceil(pr, 128) * 128, _ceil(pc // 32, 4) * 4,
                                                         dtype=torch.float8_e8m0fnu, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False) if bias else None
        self.out_dtype = out_dtype

    @classmethod
    def from_linear(cls, old: nn.Linear, device=None) -> "MXFP8Linear":
        w = old.weight.detach()
        where = device if device is not None else w.device
        new = cls(old.in_features, old.out_features, old.bias is not None,
                  bias_dtype=old.bias.dtype if old.bias is not None else torch.float32,
                  out_dtype=w.dtype if w.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16, device="meta")
        data, scales = quantize_mxfp8(w.to(where))
        new.weight, new.weight_scale = data.to(w.device), scales.to(w.device)
        if old.bias is not None:
            new.bias = nn.Parameter(old.bias.detach().clone(), requires_grad=False)
        return new

    def _quantize(self, h: torch.Tensor):
        """The input cut to mxfp8: comfy-kitchen's one fused kernel where it can run, FunUI's own steps otherwise. The first call checks the
        kernel gives the same bytes as the reference; a different answer turns it off."""
        ck = _use_kitchen(h.device, "quantize_mxfp8")
        if ck is None:
            return quantize_mxfp8(h)
        try:
            qx, sx = ck.quantize_mxfp8(h, True)
            if "mxfp8-checked" not in _BROKEN:
                _BROKEN.add("mxfp8-checked")
                ref, ref_scale = quantize_mxfp8(h[:64])
                if not torch.equal(qx[: ref.shape[0]].view(torch.uint8), ref.view(torch.uint8)[: ref.shape[0]]) and not torch.equal(qx[:64].view(torch.uint8), ref.view(torch.uint8)[:64]):
                    _BROKEN.discard("mxfp8-checked")
                    _turn_off("quantize_mxfp8", "its result differs from the reference")
                    return quantize_mxfp8(h)
            return qx, sx
        except Exception as exc:                            # noqa: BLE001 -- any failure: the plain path, said once
            if "OutOfMemory" in type(exc).__name__:
                _BROKEN.discard("mxfp8-checked")                # the check did not run: it runs on the next call
            _turn_off("quantize_mxfp8", f"{type(exc).__name__}: {exc}")
            return quantize_mxfp8(h)

    def dequantized(self, dtype=torch.float32) -> torch.Tensor:
        return dequantize_mxfp8(self.weight, self.weight_scale, dtype)[: self.out_features, : self.in_features]

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        h = x.reshape(-1, shape[-1])
        rows = h.shape[0]
        qx, sx = self._quantize(h)
        bias = None if self.bias is None else self.bias
        if mxfp8_fast(x.device):
            y = F.scaled_mm(qx, self.weight.t(), scale_a=sx, scale_recipe_a=F.ScalingType.BlockWise1x32,
                            scale_b=self.weight_scale, scale_recipe_b=F.ScalingType.BlockWise1x32,
                            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                            output_dtype=self.out_dtype)
            y = y[:rows, : self.out_features]
            if bias is not None:
                y = y + bias.to(y.dtype)
        else:
            dtype = torch.float32 if x.device.type == "cpu" else self.out_dtype
            a = dequantize_mxfp8(qx, sx, dtype)[:rows, : self.in_features]
            y = F.linear(a, self.dequantized(dtype), None if bias is None else bias.to(dtype))
        return y.reshape(*shape[:-1], self.out_features).to(x.dtype)


def mxfp8_from_gguf(old: "GGUFLinear", device=None) -> MXFP8Linear:
    """A GGUF layer repacked to mxfp8: unpacked to bf16 on `device` one layer at a time (the card does the rounding; only this layer is ever
    held in bf16), then cut to mxfp8 blocks. The result stays where the packed bytes were."""
    home = old.weight.device
    where = device if device is not None else home
    new = MXFP8Linear(old.in_features, old.out_features, old.bias is not None,
                      bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, out_dtype=torch.bfloat16, device="meta")
    from .gguf_dequant import unpack
    w = unpack(old.weight.to(where), old.kind, old.out_features, old.in_features, torch.bfloat16)
    data, scales = quantize_mxfp8(w)
    new.weight, new.weight_scale = data.to(home), scales.to(home)
    if old.bias is not None:
        new.bias = nn.Parameter(old.bias.detach().clone(), requires_grad=False)
    return new


def to_mxfp8(model: nn.Module, names, device=None):
    """Swap the named Linear layers for mxfp8 ones made from their weights. -> (converted, left out: width not a
    multiple of 32 or not float). `device`: where the rounding is done (a GPU is much faster), not where it stays."""
    done, odd = 0, 0
    for name in names:
        parent, attr = _parent(model, name)
        old = getattr(parent, attr)
        if isinstance(old, PackedInt8Linear) and old.in_features % MX_BLOCK == 0:
            old.become((), device)
        if isinstance(old, Int8RotLinear) and old.in_features % MX_BLOCK == 0:   # an int8 file's layer: back to the original basis, then mxfp8
            from types import SimpleNamespace
            w = old.dequantized(device).to(torch.bfloat16)
            shim = SimpleNamespace(in_features=old.in_features, out_features=old.out_features, weight=w, bias=old.bias)
            new = MXFP8Linear.from_linear(shim, device=device)
            new.weight, new.weight_scale = new.weight.to(old.weight.device), new.weight_scale.to(old.weight.device)
            setattr(parent, attr, new)
            done += 1
            continue
        if isinstance(old, GGUFLinear):                                   # a GGUF file's layer: repacked, so it runs on the FP8 tensor cores
            if old.in_features % MX_BLOCK:
                odd += 1
                continue
            setattr(parent, attr, mxfp8_from_gguf(old, device=device))
            done += 1
            continue
        if not isinstance(old, nn.Linear) or not old.weight.dtype.is_floating_point or old.in_features % MX_BLOCK:
            odd += 1
            continue
        setattr(parent, attr, MXFP8Linear.from_linear(old, device=device))
        done += 1
    return done, odd


def int8_rot_from_linear(old: nn.Linear, group: int = 256, device=None) -> "Int8RotLinear":
    """The layer as ComfyUI's int8 + rotation: the weight rotated in groups of `group` (Hadamard), then int8 rows with one scale each."""
    w = old.weight.detach()
    dev = device if device is not None else w.device
    w = w.to(dev, torch.float32)
    o, i = w.shape
    rotated = (w.reshape(o, i // group, group) @ hadamard(group, dev, torch.float32)).reshape(o, i)
    scale = (rotated.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
    layer = Int8RotLinear(i, o, old.bias is not None, group=group, bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device="cpu")
    layer.weight = (rotated / scale).round_().clamp_(-128.0, 127.0).to(torch.int8).cpu()
    layer.weight_scale = scale.cpu()
    if old.bias is not None:
        layer.bias = nn.Parameter(old.bias.detach().cpu(), requires_grad=False)
    return layer


class LazyInt8Linear(nn.Linear):
    """A Linear that becomes int8 + rotation (the same layer, in place) once the run knows the changes to fold into it.

    Until then it is the plain layer over the file's own weight (file-backed: no copy in host memory), so a run that never gets that far still
    works. `become` makes the int8 weight straight from the file's weight with the changes added in float32, once, and keeps no copy of the
    original: the file's weight stays the source for a rebuild with other changes."""

    group = 256

    def merge_low_rank(self, changes, device=None, keep: bool = True) -> None:
        self.become(changes, device)

    def merge_holds(self) -> bool:
        return False

    def _take_source(self):
        source = self.weight.detach()
        self._parameters.pop("weight")
        return source

    def become(self, changes=(), device=None) -> None:
        source, group = self._take_source(), self.group
        self.__class__ = Int8RotLinear
        self.group = group
        self.draft = None
        self._source = source
        self._merged = False
        self.build_from_source(changes, device)
        if self.__dict__.pop("draft_wanted", False):
            self.add_fp4_draft(device)


PACKED_PARTS = ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "weight_correction")
PACKED_FORMAT = re.compile(r"(asym_)?w[3-6]a8(_int8)?")


def packed_width(rel_shape, tag: dict) -> int:
    """The input width of a layer stored in 3 to 6 bits: its own row is shorter, the group scales tell the real one."""
    return int(rel_shape[1]) * int({**(tag.get("params") or {}), **tag}.get("group_size", 16))


class PackedWeight:
    """A rotated weight stored in 3, 4, 5 or 6 bits a value (ComfyUI's W3A8 to W6A8 files), read straight from the file.

    A row holds bit planes: the low 4 bits (2 at 3 bits) of every value, then the rest. A value is a level (from the codebook, or evenly spaced
    without one) times the scale of its group, rounded to int8; every row has one scale more. `correction` shifts each group (older files).
    Layout reference: comfy_kitchen/tensor/w4a8_packed.py and backends/eager/w4a8_int8.py (Apache-2.0)."""

    def __init__(self, layer: str, rows: int, cols: int, tag: dict, weight, weight_s_rel, weight_s_channel, weight_codebook=None, weight_correction=None):
        self.rows, self.cols = rows, cols
        self.size, self.group = int(tag.get("group_size", 16)), int(tag.get("convrot_groupsize", 256)) if tag.get("convrot", True) else 0
        if weight is None or weight.dim() != 2 or weight.shape[0] != rows or weight.dtype not in (torch.int8, torch.uint8):
            raise ValueError(f"{layer}: expected {rows} rows of packed bytes, got {None if weight is None else (tuple(weight.shape), weight.dtype)}")
        self.bits = bits = weight.shape[1] * 8 // cols
        planes = {3: 64, 4: 16, 5: 64, 6: 32}
        if (bits not in planes or weight.shape[1] * 8 != cols * bits or cols % planes[bits] or self.size < 4 or cols % self.size
                or (16 % self.size and self.size % 16) or (bits != 4 and self.size < 16)):
            raise ValueError(f"{layer}: {weight.shape[1]} packed bytes and groups of {self.size} do not fit a width of {cols}")
        if self.group and (cols % self.group or self.group & (self.group - 1) or self.group.bit_length() % 2 == 0):
            raise ValueError(f"{layer}: a rotation in groups of {self.group} does not fit a width of {cols}")
        if weight_s_rel is not None and weight_s_rel.dtype == torch.uint8:
            weight_s_rel = weight_s_rel.view(torch.float8_e4m3fn)
        groups = cols // self.size
        wanted = {"weight_s_rel": (weight_s_rel, (rows, groups)), "weight_s_channel": (weight_s_channel, (rows,))}
        if bits == 3 or (weight_codebook is not None and bits == 4):
            wanted["weight_codebook"] = (weight_codebook, (1 << bits,))
        elif weight_codebook is not None:
            raise ValueError(f"{layer}: a {bits} bit weight has no codebook")
        if weight_correction is not None:
            wanted["weight_correction"] = (weight_correction, (groups, rows))
        for name, (t, shape) in wanted.items():
            if t is None or tuple(t.shape) != shape or not t.is_floating_point():
                raise ValueError(f"{layer}: a {bits} bit weight needs {name} of shape {shape}, got {None if t is None else (tuple(t.shape), t.dtype)}")
        self.tensors = {k: v for k, v in zip(PACKED_PARTS, (weight, weight_s_rel, weight_s_channel, weight_codebook, weight_correction)) if v is not None}

    @property
    def device(self):
        return self.tensors["weight"].device

    def _codes(self, data: torch.Tensor) -> torch.Tensor:
        """The packed rows as whole numbers, one byte each."""
        cols, bits = self.cols, self.bits
        out = torch.empty((len(data), cols), dtype=torch.uint8, device=data.device)
        low = 2 if bits == 3 else 4
        planes = [(data[:, :cols * low // 8], low, 0)]
        if bits != 4:
            planes.append((data[:, cols * low // 8:], bits - low, low))
        for plane, width, shift in planes:
            each, mask = 8 // width, (1 << width) - 1
            for j in range(each):
                part = ((plane >> (width * j)) & mask) << shift
                if shift:
                    out[:, j::each] |= part
                else:
                    out[:, j::each] = part
        return out

    def unpack(self, device=None):
        """(int8 weight [rows, cols], scale [rows, 1]) in the rotated basis, worked out on `device` a slice of rows at a time."""
        dev = torch.device(device) if device is not None else self.device
        t = {k: v.to(dev) for k, v in self.tensors.items()}
        channel, book, shift = t["weight_s_channel"].float(), t.get("weight_codebook"), t.get("weight_correction")
        if book is None:
            book = torch.arange(1 << self.bits, device=dev, dtype=torch.float32) - (1 << (self.bits - 1))
        book = book.float()
        weight, scale = torch.empty((self.rows, self.cols), dtype=torch.int8, device=dev), channel.reshape(-1, 1).clone()
        chunk = max(1, ((1 << 20) if dev.type == "cpu" else (1 << 26)) // self.cols)
        for i in range(0, self.rows, chunk):
            codes = self._codes(t["weight"][i:i + chunk].view(torch.uint8))
            values = book[codes.int()].view(len(codes), -1, self.size)
            values.mul_(t["weight_s_rel"][i:i + chunk].float().unsqueeze(-1)).round_().clamp_(-127, 127)
            if shift is not None:                               # a shifted group no longer fits the row's grid: the row gets a new scale
                ch = channel[i:i + chunk].reshape(-1, 1, 1)
                values = values * ch + shift[:, i:i + chunk].t().float().unsqueeze(-1)
                scale[i:i + chunk] = (values.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-30).unsqueeze(1)
                values = (values / scale[i:i + chunk].unsqueeze(-1)).round_().clamp_(-127, 127)
            weight[i:i + chunk] = values.reshape(len(codes), self.cols).to(torch.int8)
        return weight, scale

    def to(self, device=None, dtype=torch.float32, copy: bool = True) -> torch.Tensor:
        """The weight in the original basis, as a new tensor."""
        q, scale = self.unpack(device)
        w = q.float() * scale
        if self.group:
            w = (w.reshape(self.rows, -1, self.group) @ hadamard(self.group, w.device, torch.float32).T).reshape(self.rows, self.cols)
        return w.to(dtype)


class PackedInt8Linear(LazyInt8Linear):
    """A layer whose weight stays in the file's 3 to 6 bits. `become` unpacks it once to int8 (what a card with the room does: no work per call);
    until then every call unpacks it, so the layer never takes more memory than its file."""

    exact_input = False

    def __init__(self, source: PackedWeight, bias: bool, bias_dtype=torch.float32, device=None):
        nn.Module.__init__(self)
        self.in_features, self.out_features, self.group = source.cols, source.rows, source.group
        self._layout = {k: v for k, v in source.__dict__.items() if k != "tensors"}
        for name in PACKED_PARTS:
            t = source.tensors.get(name)
            if t is not None:
                self.register_buffer(name, torch.empty(t.shape, dtype=t.dtype, device=device))
        self.bias = nn.Parameter(torch.empty(source.rows, dtype=bias_dtype, device=device), requires_grad=False) if bias else None

    def packed(self) -> PackedWeight:
        """The weight as it sits in the layer now."""
        held = PackedWeight.__new__(PackedWeight)
        held.__dict__.update(self._layout, tensors={k: self._buffers[k] for k in PACKED_PARTS if self._buffers.get(k) is not None})
        return held

    def _take_source(self) -> PackedWeight:
        source = self.packed()
        for name in source.tensors:
            self._buffers.pop(name)
        return source

    def dequantized(self, device=None) -> torch.Tensor:
        return self.packed().to(device)

    def _unpacked(self) -> Int8RotLinear:
        layer = Int8RotLinear(self.in_features, self.out_features, False, self.group, device="meta")
        layer.weight, layer.weight_scale = self.packed().unpack()
        layer.bias, layer.exact_input = self.bias, self.exact_input
        layer.__dict__["counted_as"] = self
        return layer

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._unpacked()(x)

    def forward_swiglu(self, h: torch.Tensor) -> torch.Tensor:
        return self._unpacked().forward_swiglu(h)


def to_int8_rot(model: nn.Module, names, group: int = 256, device=None, lazy: bool = False):
    """Swap the named Linear layers for int8 + rotation ones made from their weights. -> (converted, left out: width not a multiple of
    the group, or not float). `device`: where the rounding is done, not where it stays."""
    done, odd = 0, 0
    for name in names:
        parent, attr = _parent(model, name)
        old = getattr(parent, attr)
        if not isinstance(old, nn.Linear) or not old.weight.dtype.is_floating_point or old.in_features % group:
            odd += 1
            continue
        if lazy:
            old.__class__ = LazyInt8Linear                  # the same layer object: hooks and changes placed on it stay valid
            done += 1
            continue
        setattr(parent, attr, int8_rot_from_linear(old, group, device))
        done += 1
    return done, odd


class GGUFLinear(nn.Module):
    """A Linear whose weight stays in a GGUF file's quantized blocks and is unpacked, one call at a time, while it is used
    (as ComfyUI-GGUF does): the model keeps the size of its file, in exchange for some speed."""

    def __init__(self, in_features: int, out_features: int, bias: bool, kind: str, row_bytes: int,
                 bias_dtype=torch.float32, device=None):
        super().__init__()
        self.in_features, self.out_features, self.kind = in_features, out_features, kind
        self.register_buffer("weight", torch.empty(out_features, row_bytes, dtype=torch.uint8, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False) if bias else None

    def dequantized(self, dtype=torch.bfloat16) -> torch.Tensor:
        from .gguf_dequant import unpack
        return unpack(self.weight, self.kind, self.out_features, self.in_features, dtype)

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
        h = x.to(dtype)
        return F.linear(h, self.dequantized(dtype), None if self.bias is None else self.bias.to(dtype)).to(x.dtype)


class FP8TensorLinear(nn.Module):
    """A Linear whose weight is float8 (e4m3) with ONE scale for the whole tensor (what ComfyUI's float8 files hold). On a card with float8 matrix
    units the input is cut to float8 too (its own scale, or the file's) and the product is one scaled_mm; elsewhere, and if that ever fails or
    disagrees on its first call, the weight is widened to the input's type and used as a plain Linear."""

    def __init__(self, in_features: int, out_features: int, bias: bool, has_input_scale: bool = False,
                 bias_dtype=torch.float32, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32, device=device))
        if has_input_scale:
            self.register_buffer("input_scale", torch.ones((), dtype=torch.float32, device=device))
        else:
            self.input_scale = None
        self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False) if bias else None

    def dequantized(self, dtype=torch.float32) -> torch.Tensor:
        return (self.weight.float() * self.weight_scale.float()).to(dtype)

    def _plain(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
        return F.linear(x.to(dtype), self.dequantized(dtype), None if self.bias is None else self.bias.to(dtype)).to(x.dtype)

    def _matrix_units(self, x: torch.Tensor) -> bool:
        return (x.device.type == "cuda" and "fp8_tensor" not in _BROKEN and hasattr(torch, "_scaled_mm") and torch.cuda.is_available()
                and torch.cuda.get_device_capability(x.device) >= (8, 9) and x.dtype in (torch.bfloat16, torch.float16)
                and self.in_features % 16 == 0 and self.out_features % 16 == 0)

    def _fast(self, x: torch.Tensor) -> torch.Tensor:
        limit = torch.finfo(torch.float8_e4m3fn).max
        flat = x.reshape(-1, x.shape[-1])
        scale = self.input_scale.float() if self.input_scale is not None else (flat.abs().amax().float() / limit).clamp(min=1e-12)
        q = (flat.float() / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(q, self.weight.t(), scale_a=scale.reshape(()), scale_b=self.weight_scale.float().reshape(()),
                               bias=None if self.bias is None else self.bias.to(x.dtype), out_dtype=x.dtype)
        return out.reshape(*x.shape[:-1], self.out_features)

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._matrix_units(x):
            return self._plain(x)
        try:
            if "fp8_tensor" not in _CHECKED:
                probe = x.reshape(-1, x.shape[-1])[:32]
                got, want = self._fast(probe).float(), self._plain(probe).float()
                if not torch.isfinite(got).all() or (got - want).abs().max() > 0.1 * max(1.0, want.abs().max().item()):
                    _turn_off("fp8_tensor", "its answer differed from the plain path")
                    return self._plain(x)
                _CHECKED.add("fp8_tensor")
            return self._fast(x)
        except Exception as exc:                                    # noqa: BLE001 -- a kernel this card or build cannot run costs speed, not the run
            _turn_off("fp8_tensor", f"{type(exc).__name__}: {exc}")
            return self._plain(x)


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
    for key in [k for k in state if k.endswith(".gguf_type")]:
        layer = key[: -len(".gguf_type")]
        from .gguf_dequant import LAYOUT, unpack
        from .gguf_weights import kind_name
        import gguf
        kind = kind_name(gguf.GGMLQuantizationType(int(out.pop(key))))
        packed = out[f"{layer}.weight"]
        try:
            parent, name = _parent(model, layer)
            old = getattr(parent, name)
        except AttributeError:
            old = None
        cols = LAYOUT[kind][0] * (packed.shape[1] // LAYOUT[kind][1])
        where = device if device is not None else next(iter(old.parameters()), torch.empty(0)).device if old is not None else None
        if isinstance(old, nn.Linear) and old.in_features == cols and old.out_features == packed.shape[0]:
            new = GGUFLinear(cols, packed.shape[0], old.bias is not None, kind, packed.shape[1],
                             bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device=where)
            setattr(parent, name, new)
        else:                                                  # a layer that is not a plain Linear: widen it here
            out[f"{layer}.weight"] = unpack(packed, kind, packed.shape[0], cols)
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
        elif PACKED_FORMAT.fullmatch(str(fmt)):
            source = PackedWeight(layer, old.out_features, old.in_features, tag, **{k: out.get(f"{layer}.{k}") for k in PACKED_PARTS})
            new = PackedInt8Linear(source, old.bias is not None, bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device=where)
            new.exact_input = full_precision
            for part, t in source.tensors.items():
                out[f"{layer}.{part}"] = t                     # the group scales read as float8 where a file stores them as plain bytes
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
        elif fmt in ("float8_e4m3fn", "float8_e4m3fn_scaled", "float8_tensorwise"):
            new = FP8TensorLinear(old.in_features, old.out_features, old.bias is not None, f"{layer}.input_scale" in out,
                                  bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device=where)
            if f"{layer}.weight_scale" in out:
                out[f"{layer}.weight_scale"] = out[f"{layer}.weight_scale"].reshape(()).float()
            if f"{layer}.input_scale" in out:
                out[f"{layer}.input_scale"] = out[f"{layer}.input_scale"].reshape(()).float()
        elif fmt == "mxfp8":
            new = MXFP8Linear(old.in_features, old.out_features, old.bias is not None,
                              bias_dtype=old.bias.dtype if old.bias is not None else torch.float32, device=where)
        else:
            raise ValueError(f"{layer} uses the weight format {fmt!r}, which this FunUI does not run yet. It runs int8_tensorwise (with or without "
                             "rotation), w3a8 to w6a8, float8_e4m3fn (one scale for the tensor), mxfp8, nvfp4 and GGUF files.")
        setattr(parent, name, new)
    return out


def _row_scale(out: Dict[str, torch.Tensor], layer: str, rows: int) -> None:
    scale = out.get(f"{layer}.weight_scale")
    if scale is not None and scale.numel() == 1:
        out[f"{layer}.weight_scale"] = scale.reshape(1, 1).float().expand(rows, 1).clone()
    elif scale is not None:
        out[f"{layer}.weight_scale"] = scale.reshape(rows, 1)


# --- fp8 with rotation, and the fp4 draft --------------------------------------------------------------------------
#
# FP8RotLinear: the weight in the rotated basis (R = W H, Hadamard in groups of 256, as the int8 files use), stored as float8 (e4m3) with
# ONE scale for the whole tensor. The rotation spreads the few very large channels over their group, so one scale fits. The input is
# rotated the same way and cut to float8 with one scale too, and the product is one tensor-wise scaled_mm: the plainest and fastest FP8
# product the card has (measured 533 TFLOPS on an RTX PRO 6000 against 264 for block-scaled mxfp8 and 178 for torch int8).
#
# The fp4 draft (optional): beside the fp8 weight, a 4-bit copy for the small first stage of Two stages only. As in SVDQuant (Li et al.,
# arXiv 2411.05007; MIT HAN Lab's Nunchaku), the weight is split into a small low-rank part kept in bf16 (rank 32, from the largest singular
# values) and the rest, which is what is cut to nvfp4. The low-rank part carries what 4 bits would lose most of; plain nvfp4 alone was too
# lossy. The draft runs only while `draft_stage(True)` is on; everything else uses the fp8 weight.

F4_MAX = 6.0
_DRAFT = {"on": False}


class draft_stage:
    """`with draft_stage(True):` layers that hold an fp4 draft use it inside the block (the first stage of Two stages)."""

    def __init__(self, on: bool):
        self.on, self.was = bool(on), None

    def __enter__(self):
        self.was, _DRAFT["on"] = _DRAFT["on"], self.on
        return self

    def __exit__(self, *exc):
        _DRAFT["on"] = self.was
        return False


def _e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """Each value to the nearest 4-bit float (E2M1) code 0..15 (sign in the high bit); a tie goes to the smaller magnitude."""
    grid = torch.tensor(E2M1[:8], dtype=torch.float32, device=x.device)
    mag = x.abs().clamp(max=F4_MAX)
    idx = (mag.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    sign = (x < 0) & (idx > 0)
    return (idx + sign.to(idx.dtype) * 8).to(torch.uint8)


def quantize_nvfp4(w: torch.Tensor):
    """[rows, cols] float (cols a multiple of 16) -> (packed uint8 [rows, cols/2] high nibble first, block scales fp8 in the tiled layout,
    tensor scale float32): the layout dequantize_nvfp4 and the FP4 tensor cores read."""
    rows, cols = w.shape
    if cols % 16:
        raise ValueError(f"{cols} columns do not split into blocks of 16.")
    w = w.float()
    tensor_scale = (w.abs().amax() / (F8_MAX * F4_MAX)).clamp(min=1e-30)
    blocks = w.reshape(rows, cols // 16, 16)
    need = blocks.abs().amax(dim=-1) / F4_MAX / tensor_scale
    scale8 = need.clamp(max=F8_MAX).to(torch.float8_e4m3fn)
    real = scale8.float() * tensor_scale
    real = torch.where(real == 0, torch.ones_like(real), real)
    codes = torch.empty(rows, cols, dtype=torch.uint8, device=w.device)
    for i in range(0, rows, 512):                                   # in slices: the nearest-code search is 8 values wide
        codes[i:i + 512] = _e2m1_round(blocks[i:i + 512] / real[i:i + 512].unsqueeze(-1)).reshape(-1, cols)
    packed = (codes[:, 0::2] << 4) | codes[:, 1::2]
    tiled = block_scales(scale8.float()).to(torch.float8_e4m3fn)
    return packed.contiguous(), tiled, tensor_scale.reshape(()).float()


def fp4_fast(device) -> bool:
    return _use_kitchen(device, "scaled_mm_nvfp4") is not None


def fp8_rot_fast(device) -> bool:
    """True where the tensor-wise FP8 product is offered: a Blackwell-class card (compute 10.0 and up) with torch's scaled_mm."""
    device = torch.device(device)
    return (device.type == "cuda" and hasattr(torch, "_scaled_mm") and torch.cuda.is_available()
            and torch.cuda.get_device_properties(device).major >= 10)


class FP8RotLinear(nn.Module):
    """A Linear run as float8 with one scale for the weight and one for the input, both in the rotated basis; optionally with an fp4 draft."""

    def __init__(self, in_features: int, out_features: int, bias: bool, group: int = 256, bias_dtype=torch.float32,
                 out_dtype=torch.bfloat16, device=None):
        super().__init__()
        if group and in_features % group:
            raise ValueError(f"{in_features} input features do not split into groups of {group}.")
        self.in_features, self.out_features, self.group, self.out_dtype = in_features, out_features, group, out_dtype
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False) if bias else None
        self.draft = None                       # an NVFP4Linear of the rest after the low-rank part, in the rotated basis
        self.register_buffer("lr_down", None)   # [rank, in], [out, rank] bf16 buffers, so moving the model moves them too
        self.register_buffer("lr_up", None)     # the low-rank part: y += (xr @ down^T) @ up^T

    rotate = Int8RotLinear.rotate

    @staticmethod
    def rotated_weight(old: nn.Module, group: int, device=None) -> torch.Tensor:
        """The layer's weight in the rotated basis, float32 on `device`: an int8 + rotation layer already holds it; any other is rotated here."""
        if isinstance(old, Int8RotLinear) and old.group == group:
            return old.weight.to(device).float() * old.weight_scale.to(device).float()
        if isinstance(old, Int8RotLinear):
            w = old.dequantized(device)
        elif hasattr(old, "dequantized"):
            w = old.dequantized().to(device).float()
        else:
            w = old.weight.detach().to(device).float()
        if not group:
            return w
        o, i = w.shape
        return (w.reshape(o, i // group, group) @ hadamard(group, w.device, torch.float32)).reshape(o, i)

    @classmethod
    def from_layer(cls, old: nn.Module, group: int = 256, device=None, draft_rank: int = 0) -> "FP8RotLinear":
        home = old.weight.device
        where = device if device is not None else home
        bias = getattr(old, "bias", None)
        out_dtype = old.weight.dtype if old.weight.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        new = cls(old.in_features, old.out_features, bias is not None, group,
                  bias_dtype=bias.dtype if bias is not None else torch.float32, out_dtype=out_dtype, device="meta")
        r = cls.rotated_weight(old, group, where)
        scale = (r.abs().amax() / F8_MAX).clamp(min=1e-12)
        new.weight = (r / scale).clamp_(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn).to(home)
        new.weight_scale = scale.reshape(()).float().to(home)
        if bias is not None:
            new.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        if draft_rank and old.in_features % 16 == 0:
            new.add_draft(r, draft_rank, home)
        return new

    def add_draft(self, r: torch.Tensor, rank: int, home) -> None:
        rank = max(1, min(rank, min(r.shape) - 1))
        u, s, v = torch.svd_lowrank(r, q=min(rank + 8, min(r.shape)), niter=2)
        up, down = (u[:, :rank] * s[:rank]), v[:, :rank].t()
        rest = r - up @ down
        packed, blocks, tensor_scale = quantize_nvfp4(rest)
        draft = NVFP4Linear(self.in_features, self.out_features, False, False, device="meta")
        draft.weight, draft.weight_scale, draft.weight_scale_2 = packed.to(home), blocks.to(home), tensor_scale.to(home)
        self.draft = draft
        self.lr_down, self.lr_up = down.to(torch.bfloat16).to(home), up.to(torch.bfloat16).to(home)      # buffers (registered in __init__)

    def dequantized(self, dtype=torch.float32) -> torch.Tensor:
        """The weight in the original basis (for checks)."""
        r = self.weight.float() * self.weight_scale.float()
        if self.group:
            o, i = r.shape
            r = (r.reshape(o, i // self.group, self.group) @ hadamard(self.group, r.device).T).reshape(o, i)
        return r.to(dtype)

    def _plain(self, xr: torch.Tensor, dtype) -> torch.Tensor:
        w = (self.weight.to(dtype) * self.weight_scale.to(dtype))
        return F.linear(xr.to(dtype), w)

    def _fast(self, xr: torch.Tensor) -> torch.Tensor:
        scale = (xr.abs().amax().float() / F8_MAX).clamp(min=1e-12)
        q = (xr.float() / scale).clamp_(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn)
        return torch._scaled_mm(q, self.weight.t(), scale_a=scale.reshape(()), scale_b=self.weight_scale.reshape(()), out_dtype=xr.dtype)

    def _fp8(self, xr: torch.Tensor) -> torch.Tensor:
        if not (fp8_rot_fast(xr.device) and "fp8_rot" not in _BROKEN and xr.dtype in (torch.bfloat16, torch.float16)
                and self.in_features % 16 == 0 and self.out_features % 16 == 0):
            return self._plain(xr, torch.float32 if xr.device.type == "cpu" else xr.dtype)
        try:
            if "fp8_rot" not in _CHECKED:
                probe = xr[:32]
                got, want = self._fast(probe).float(), self._plain(probe, torch.float32)
                if not torch.isfinite(got).all() or (got - want).norm() > 0.05 * want.norm().clamp(min=1e-6):
                    _turn_off("fp8_rot", "its answer differed from the plain path")
                    return self._plain(xr, xr.dtype)
                _CHECKED.add("fp8_rot")
            return self._fast(xr)
        except Exception as exc:                                    # noqa: BLE001 -- a kernel this card or build cannot run costs speed, not the run
            _turn_off("fp8_rot", f"{type(exc).__name__}: {exc}")
            return self._plain(xr, xr.dtype)

    def _fp4(self, xr: torch.Tensor) -> torch.Tensor:
        y = self.draft(xr)
        down, up = self.lr_down.to(xr.device), self.lr_up.to(xr.device)          # no-ops once they are where the input is
        low = (xr.to(down.dtype) @ down.t()) @ up.t()
        return y + low.to(y.dtype)

    @_trainable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xr = self.rotate(x).reshape(-1, shape[-1])
        drafting = _DRAFT["on"] and self.draft is not None
        DRAFT_CALLS[0] += drafting
        y = self._fp4(xr) if drafting else self._fp8(xr)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.reshape(*shape[:-1], self.out_features).to(x.dtype)


def to_fp8_rot(model: nn.Module, names, group: int = 256, device=None, draft_rank: int = 0):
    """Swap the named layers (plain, int8 + rotation, GGUF or fp8) for FP8RotLinear ones. -> (converted, left out: a width not a multiple of 16)."""
    done, odd = 0, 0
    for name in names:
        parent, attr = _parent(model, name)
        old = getattr(parent, attr)
        if isinstance(old, PackedInt8Linear):
            old.become((), device)
        plain = isinstance(old, nn.Linear) and old.weight.dtype.is_floating_point
        if not (plain or isinstance(old, (Int8RotLinear, GGUFLinear, FP8TensorLinear))) or old.in_features % 16 or old.out_features % 16:
            odd += 1
            continue
        g = group if group and old.in_features % group == 0 else 0        # a width the rotation does not divide runs unrotated
        setattr(parent, attr, FP8RotLinear.from_layer(old, g, device, draft_rank))
        done += 1
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    return done, odd


def layer_speeds(source: nn.Module, device, tokens: int = 16384, reps: int = 5) -> str:
    """The real speed of one layer in each format this card offers, at `tokens` rows: int8 (the fused kernel where it runs), mxfp8, fp8_rot
    and the fp4 draft, in TFLOPS. A CUDA card only; '' elsewhere. Every copy is made on the card and dropped after."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    from types import SimpleNamespace
    k, n = source.in_features, source.out_features
    if isinstance(source, Int8RotLinear):
        w = source.dequantized(device).to(torch.bfloat16)
    elif hasattr(source, "dequantized"):
        w = source.dequantized().to(device=device, dtype=torch.bfloat16)
    else:
        w = source.weight.detach().to(device=device, dtype=torch.bfloat16)
    plain = nn.Linear(k, n, bias=False, device=device, dtype=torch.bfloat16)
    plain.weight.data.copy_(w)
    x = torch.randn(tokens, k, device=device, dtype=torch.bfloat16)
    made = {"bf16": lambda: plain}
    if k % 256 == 0:
        made["int8"] = lambda: int8_rot_from_linear(plain, 256, device).to(device)
    if mxfp8_fast(device) and k % 32 == 0:
        made["mxfp8"] = lambda: MXFP8Linear.from_linear(SimpleNamespace(in_features=k, out_features=n, weight=w, bias=None), device=device)
    if fp8_rot_fast(device):
        made["fp8 plain"] = lambda: FP8RotLinear.from_layer(plain, 0, device)
        made["fp8_rot"] = lambda: FP8RotLinear.from_layer(plain, 256 if k % 256 == 0 else 0, device)
        if fp4_fast(device):
            made["fp4 draft"] = lambda: FP8RotLinear.from_layer(plain, 256 if k % 256 == 0 else 0, device, draft_rank=32)
    out = []
    for name, make in made.items():
        try:
            layer = make()
            ctx = draft_stage(name == "fp4 draft")
            with torch.inference_mode(), ctx:
                for _ in range(2):
                    layer(x)
                torch.cuda.synchronize(device)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(reps):
                    layer(x)
                end.record()
                torch.cuda.synchronize(device)
            ms = start.elapsed_time(end) / reps
            out.append(f"{name} {2 * tokens * k * n / (ms * 1e-3) / 1e12:.0f}")
            del layer
        except Exception as exc:                                    # noqa: BLE001 -- a format this card cannot run is said, not fatal
            out.append(f"{name} failed ({type(exc).__name__})")
    del plain, x, w
    torch.cuda.empty_cache()
    return f"one {n}x{k} layer at {tokens} tokens, TFLOPS with rotation and input cutting included: " + ", ".join(out)
