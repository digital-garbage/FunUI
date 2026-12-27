"""Triton kernels for the query edits of server.py and ltx.py. The plain versions work in about twenty small operations, each reading
and writing whole tensors; here every row is read once, worked in the card's registers and written once. Same steps, same order."""

import torch
import triton
import triton.language as tl

ROWS = 32                        # rows of one head a program works on


@triton.jit
def _steer(Q, K, O, P, PP, CAP, COUNTS, q_head, q_row, k_head, k_row, first, end, frame, tiles,
           scale, prompt, temporal, near_prompt, near_temporal, BLOCK: tl.constexpr, D: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    row = first + tile * BLOCK + tl.arange(0, BLOCK)
    dim = tl.arange(0, D)
    inside = row < end
    mask = inside[:, None]
    at = row.to(tl.int64)[:, None]
    q_at = head.to(tl.int64) * q_head + at * q_row + dim[None, :]
    k_at = head.to(tl.int64) * k_head + at * k_row + dim[None, :]
    original = tl.load(Q + q_at, mask=mask, other=0.0)
    x = original.to(tl.float32)
    before = tl.load(K + k_at - frame * k_row, mask=mask, other=0.0).to(tl.float32)
    d = (before - tl.load(K + k_at, mask=mask, other=0.0).to(tl.float32)) / scale
    p = tl.load(P + head * D + dim)[None, :]
    pp, cap = tl.load(PP + head), tl.load(CAP + head)

    dd = tl.sum(d * d, axis=1)
    pd = tl.sum(p * d, axis=1)
    det = pp * dd - pd * pd
    valid = (pp * dd > 1e-12) & (det > 1e-4 * pp * dd) & inside
    along_p, along_d = prompt * dd - temporal * pd, temporal * pp - prompt * pd
    delta = (along_p[:, None] * p + along_d[:, None] * d) / tl.where(valid, det, 1.0)[:, None]
    candidate = (x + delta).to(Q.dtype.element_ty)
    actual = candidate.to(tl.float32) - x
    norm = tl.sqrt(tl.sum(actual * actual, axis=1))
    bounded = valid & (norm <= cap)
    ok = (bounded & (tl.abs(tl.sum(actual * p, axis=1) - prompt) <= near_prompt)
          & (tl.abs(tl.sum(actual * d, axis=1) - temporal) <= near_temporal))
    tl.store(O + q_at, tl.where(ok[:, None], candidate, original), mask=mask)

    count = COUNTS + (head * tiles + tile) * 3
    tl.store(count, tl.sum(valid.to(tl.int32), axis=0))
    tl.store(count + 1, tl.sum(bounded.to(tl.int32), axis=0))
    tl.store(count + 2, tl.sum((ok & (norm > 0)).to(tl.int32), axis=0))


@triton.jit
def _previous(Q, K, O, LONGEST, q_head, q_row, k_head, k_row, first, end, frame, scale, amount, BLOCK: tl.constexpr, D: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    row = first + tile * BLOCK + tl.arange(0, BLOCK)
    dim = tl.arange(0, D)
    mask = (row < end)[:, None]
    at = row.to(tl.int64)[:, None]
    q_at = head.to(tl.int64) * q_head + at * q_row + dim[None, :]
    k_at = head.to(tl.int64) * k_head + at * k_row + dim[None, :]
    x = tl.load(Q + q_at, mask=mask, other=0.0).to(tl.float32)
    before = tl.load(K + k_at - frame * k_row, mask=mask, other=0.0).to(tl.float32)
    d = (before - tl.load(K + k_at, mask=mask, other=0.0).to(tl.float32)) / scale
    length = tl.maximum(tl.sqrt(tl.sum(d * d, axis=1)), 1e-8)
    size = tl.minimum(1.0 / length, 2.0 / tl.maximum(tl.load(LONGEST + head), 1e-8))
    tl.store(O + q_at, (x + amount * size[:, None] * d / length[:, None]).to(Q.dtype.element_ty), mask=mask)


def _untouched(q, first, end):
    """A tensor like q with every row outside first..end copied; the kernel writes the others."""
    out = torch.empty_like(q)
    out[:, :, :first] = q[:, :, :first]
    out[:, :, end:] = q[:, :, end:]
    return out


def steer(q, k, first, end, frame, p, pp, cap, prompt, temporal):
    """server.steer's rows first..end at once -> (the new q, how many rows were [valid, bounded, applied])."""
    _one, heads, _rows, dims = q.shape
    out = _untouched(q, first, end)
    tiles = -(-(end - first) // ROWS)
    counts = torch.empty((heads, tiles, 3), dtype=torch.int32, device=q.device)
    p, pp, cap = (t.float().reshape(heads, -1).contiguous() for t in (p, pp, cap))
    _steer[(tiles, heads)](q, k, out, p, pp, cap, counts, q.stride(1), q.stride(2), k.stride(1), k.stride(2), first, end, frame, tiles,
                           float(dims ** .5), float(prompt), float(temporal), .2 * abs(prompt) + .001, .2 * abs(temporal) + .001,
                           BLOCK=ROWS, D=dims, num_warps=4)
    return out, counts.sum((0, 1))


def previous(q, k, end, frame, longest, amount):
    """ltx.toward_previous's rows frame..end at once."""
    _one, heads, _rows, dims = q.shape
    out = _untouched(q, frame, end)
    _previous[(-(-(end - frame) // ROWS), heads)](q, k, out, longest.float().reshape(heads).contiguous(), q.stride(1), q.stride(2), k.stride(1), k.stride(2),
                                                  frame, end, frame, float(dims ** .5), float(amount), BLOCK=ROWS, D=dims, num_warps=4)
    return out
