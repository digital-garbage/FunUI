"""Unpack GGUF quantized blocks with torch, on whatever device the blocks sit on.

The block layouts are those of llama.cpp's ggml (MIT), checked here against the `gguf` package's reference
unpacker on random blocks. Only the common types are done in torch; the rest are widened at load by the
reference unpacker (see gguf_weights).
"""

import torch

QK_K = 256
# type name -> (elements per block, bytes per block)
LAYOUT = {"Q8_0": (32, 34), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
          "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210)}


def _f16(raw: torch.Tensor) -> torch.Tensor:
    """[n, 2] bytes -> [n, 1] float32."""
    return raw.contiguous().view(torch.float16).to(torch.float32)


def _nibbles(qs: torch.Tensor) -> torch.Tensor:
    """[n, k] bytes -> [n, 2k]: the low nibbles of the k bytes, then the high ones."""
    return torch.cat([qs & 0x0F, qs >> 4], dim=1)


def _scale_min(scales: torch.Tensor):
    """The 12 packed bytes of Q4_K and Q5_K -> eight 6-bit scales and eight 6-bit minimums, each [n, 8]."""
    s = scales.reshape(-1, 3, 4)
    d, m, md = s[:, 0], s[:, 1], s[:, 2]
    sc = torch.cat([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], dim=1)
    mn = torch.cat([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], dim=1)
    return sc.to(torch.float32), mn.to(torch.float32)


def dequantize(blocks: torch.Tensor, kind: str) -> torch.Tensor:
    """[n, bytes per block] uint8 -> [n, elements per block] float32."""
    n = blocks.shape[0]
    if kind == "Q8_0":
        return blocks[:, 2:].contiguous().view(torch.int8).to(torch.float32) * _f16(blocks[:, :2])
    if kind == "Q4_0":
        return (_nibbles(blocks[:, 2:]).to(torch.float32) - 8.0) * _f16(blocks[:, :2])
    if kind == "Q4_1":
        return _nibbles(blocks[:, 4:]).to(torch.float32) * _f16(blocks[:, :2]) + _f16(blocks[:, 2:4])
    if kind in ("Q5_0", "Q5_1"):
        off = 2 if kind == "Q5_0" else 4
        qh = blocks[:, off:off + 4].contiguous().view(torch.int32)
        bits = ((qh >> torch.arange(32, device=blocks.device, dtype=torch.int32).reshape(1, 32)) & 1)
        q = (_nibbles(blocks[:, off + 4:]).to(torch.int32) | (bits << 4)).to(torch.float32)
        if kind == "Q5_0":
            return (q - 16.0) * _f16(blocks[:, :2])
        return q * _f16(blocks[:, :2]) + _f16(blocks[:, 2:4])
    if kind == "Q2_K":
        scales, qs, d, dmin = blocks[:, :16], blocks[:, 16:80], _f16(blocks[:, 80:82]), _f16(blocks[:, 82:84])
        dl = (d * (scales & 0x0F).to(torch.float32)).reshape(n, 16, 1)
        ml = (dmin * (scales >> 4).to(torch.float32)).reshape(n, 16, 1)
        shift = torch.tensor([0, 2, 4, 6], device=blocks.device, dtype=torch.uint8).reshape(1, 1, 4, 1)
        q = ((qs.reshape(n, -1, 1, 32) >> shift) & 3).reshape(n, 16, 16).to(torch.float32)
        return (dl * q - ml).reshape(n, QK_K)
    if kind == "Q3_K":
        hmask, qs, scales, d = blocks[:, :32], blocks[:, 32:96], blocks[:, 96:108], _f16(blocks[:, 108:110])
        low, high = scales[:, :8], scales[:, 8:]
        two = torch.tensor([0, 4], device=blocks.device, dtype=torch.uint8).reshape(1, 2, 1)
        four = torch.tensor([0, 2, 4, 6], device=blocks.device, dtype=torch.uint8).reshape(1, 4, 1)
        low = ((low.reshape(n, 1, 8) >> two).reshape(n, 16)) & 0x0F
        high = ((high.reshape(n, 1, 4) >> four).reshape(n, 16)) & 0x03
        sc = ((low | (high << 4)).to(torch.int8) - 32).to(torch.float32)
        dl = (d * sc).reshape(n, 16, 1)
        shift4 = torch.tensor([0, 2, 4, 6], device=blocks.device, dtype=torch.uint8).reshape(1, 1, 4, 1)
        shift8 = torch.arange(8, device=blocks.device, dtype=torch.uint8).reshape(1, 1, 8, 1)
        ql = ((qs.reshape(n, -1, 1, 32) >> shift4).reshape(n, 16, 16)) & 3
        qh = ((hmask.reshape(n, -1, 1, 32) >> shift8).reshape(n, 16, 16)) & 1
        qh = qh ^ 1                                              # the offset is zero where the mask bit is set
        q = (ql.to(torch.int8) - (qh << 2).to(torch.int8)).to(torch.float32)
        return (dl * q).reshape(n, QK_K)
    if kind in ("Q4_K", "Q5_K"):
        d, dmin = _f16(blocks[:, :2]), _f16(blocks[:, 2:4])
        sc, mn = _scale_min(blocks[:, 4:16])
        dl, ml = (d * sc).reshape(n, -1, 1), (dmin * mn).reshape(n, -1, 1)
        shift2 = torch.tensor([0, 4], device=blocks.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
        if kind == "Q4_K":
            q = ((blocks[:, 16:].reshape(n, -1, 1, 32) >> shift2) & 0x0F).reshape(n, -1, 32).to(torch.float32)
        else:
            qh, qs = blocks[:, 16:48], blocks[:, 48:]
            shift8 = torch.arange(8, device=blocks.device, dtype=torch.uint8).reshape(1, 1, 8, 1)
            ql = ((qs.reshape(n, -1, 1, 32) >> shift2) & 0x0F).reshape(n, -1, 32)
            hi = ((qh.reshape(n, -1, 1, 32) >> shift8) & 1).reshape(n, -1, 32)
            q = (ql | (hi << 4)).to(torch.float32)
        return (dl * q - ml).reshape(n, QK_K)
    if kind == "Q6_K":
        ql, qh, scales, d = blocks[:, :128], blocks[:, 128:192], blocks[:, 192:208], _f16(blocks[:, 208:210])
        dl = (d * scales.contiguous().view(torch.int8).to(torch.float32)).reshape(n, 16, 1)
        shift2 = torch.tensor([0, 4], device=blocks.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
        shift4 = torch.tensor([0, 2, 4, 6], device=blocks.device, dtype=torch.uint8).reshape(1, 1, 4, 1)
        lo = ((ql.reshape(n, -1, 1, 64) >> shift2) & 0x0F).reshape(n, -1, 32)
        hi = ((qh.reshape(n, -1, 1, 32) >> shift4) & 0x03).reshape(n, -1, 32)
        q = ((lo | (hi << 4)).to(torch.int8) - 32).reshape(n, 16, 16).to(torch.float32)
        return (dl * q).reshape(n, QK_K)
    raise ValueError(f"The GGUF storage type {kind} is not unpacked here.")


def unpack(packed: torch.Tensor, kind: str, rows: int, cols: int, dtype=torch.bfloat16) -> torch.Tensor:
    """A weight of `rows` x `cols` from its packed bytes [rows, bytes per row]."""
    per, size = LAYOUT[kind]
    return dequantize(packed.reshape(-1, size), kind).reshape(rows, cols).to(dtype)
