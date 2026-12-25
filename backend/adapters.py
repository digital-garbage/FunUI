"""LoHa, LoKr and OFT: the maths of the three adapter kinds beyond a plain low-rank pair, shared by training and by generation.

Each works on a linear or a convolution layer. LoHa and LoKr add a weight change to the layer's output (x times the change); OFT turns the layer's output
channels block by block with an orthogonal matrix. Names and shapes follow LyCORIS and ComfyUI's weight adapters (GPL-3, ComfyUI authors).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def factorization(dimension: int, factor: int = -1):
    """(m, n) with m * n == dimension, n >= m, m the divisor nearest `factor` (the squarest split for a negative factor)."""
    if factor > 0 and dimension % factor == 0 and dimension >= factor ** 2:
        m, n = factor, dimension // factor
        return (n, m) if m > n else (m, n)
    if factor < 0:
        factor = dimension
    m, n = 1, dimension
    length = m + n
    while m < n:
        new_m = m + 1
        while dimension % new_m != 0:
            new_m += 1
        new_n = dimension // new_m
        if new_m + new_n > length or new_m > factor:
            break
        m, n = new_m, new_n
    return (n, m) if m > n else (m, n)


def loha_weight(w1a, w1b, w2a, w2b, scale: float = 1.0):
    """The weight change [out, in] of a LoHa: the elementwise product of two low-rank products."""
    return ((w1a @ w1b) * (w2a @ w2b)) * scale


def lokr_weight(w1, w2, scale: float = 1.0):
    """The weight change [out, in] of a LoKr: the Kronecker product of a small matrix and another."""
    return torch.kron(w1, w2) * scale


def oft_matrix(blocks, constraint: float = 0.0):
    """The orthogonal blocks [n, b, b] (a Cayley transform of the skew-symmetric part of `blocks`), in float32."""
    blocks = blocks.float()
    eye = torch.eye(blocks.shape[-1], device=blocks.device, dtype=blocks.dtype)
    q = blocks - blocks.transpose(1, 2)
    if constraint > 0:
        norm = torch.norm(q) + 1e-8
        if norm > constraint:
            q = q * constraint / norm
    return (eye + q) @ torch.linalg.inv(eye - q)


def oft_rotate(y, r, bias=None):
    """Turn the output channels of y [..., out] block by block with r [n, b, b]; a layer's bias stays where it is."""
    if bias is not None:
        y = y - bias.to(y.dtype)
    n, b, _ = r.shape
    blocked = y.reshape(*y.shape[:-1], n, b)
    out = torch.einsum("knm,...kn->...km", r.to(y.dtype), blocked).reshape(y.shape)
    return out if bias is None else out + bias.to(y.dtype)


class Weighted:
    """An addition to a layer from a full weight change that is built on first use and kept per device and type.
    `conv` is the layer itself when it is a convolution: the change is then a kernel run with that layer's stride and padding."""

    def __init__(self, build, scale: float = 1.0, conv=None):
        self.build, self.scale, self.conv, self.cache = build, scale, conv, {}

    def apply(self, x, out):
        key = (out.device, out.dtype)
        w = self.cache.get(key)
        if w is None:
            self.cache.clear()
            w = self.cache[key] = self.build().to(device=out.device, dtype=out.dtype)
        if self.conv is None:
            return out + F.linear(x.to(out.dtype), w) * self.scale
        c = self.conv
        run = (F.conv1d, F.conv2d, F.conv3d)[len(c.kernel_size) - 1]
        w = w.reshape(c.out_channels, c.in_channels // c.groups, *c.kernel_size)
        return out + run(x.to(out.dtype), w, stride=c.stride, padding=c.padding, dilation=c.dilation, groups=c.groups) * self.scale


class Rotation:
    """OFT beside a layer: the output turned block by block."""

    needs_bias = True

    def __init__(self, blocks, constraint: float = 0.0, strength: float = 1.0, conv=None):
        self.blocks, self.constraint, self.strength, self.conv, self.cache = blocks, constraint, strength, conv, {}

    def matrix(self, device, dtype):
        key = (device, dtype)
        r = self.cache.get(key)
        if r is None:
            self.cache.clear()
            r = oft_matrix(self.blocks.to(device), self.constraint)
            eye = torch.eye(r.shape[-1], device=device, dtype=r.dtype)
            r = (r * self.strength + (1 - self.strength) * eye).to(dtype)
            self.cache[key] = r
        return r

    def apply(self, x, out, bias=None):
        r = self.matrix(out.device, out.dtype)
        if self.conv is None:
            return oft_rotate(out, r, bias)
        return oft_rotate(out.movedim(1, -1), r, bias).movedim(-1, 1)          # a convolution keeps its channels second
