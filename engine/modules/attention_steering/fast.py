"""Runs the query edits on the card's own kernels (kernels.py) where they fit, and says when they do not."""

from collections import Counter

from backend import quant

NAME = "steering"
RAN = Counter()                  # edits done by the "fast" kernel and by the "plain" steps since the backend started


def usable(q, k):
    """An NVIDIA card with Triton, half precision, one clip at a time and rows whose numbers lie side by side."""
    import torch
    dims = q.shape[-1]
    if (NAME in quant._BROKEN or not (q.is_cuda and k.is_cuda) or q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype
            or q.shape[0] != 1 or dims & (dims - 1) or not 16 <= dims <= 256 or q.stride(3) != 1 or k.stride(3) != 1):
        return False
    try:
        from . import kernels  # noqa: F401
    except ImportError:
        return False
    return True


_checked = set()                 # the edits whose first call here agreed with the plain steps


def said(before):
    """Which way the edits since `before`, a copy of RAN, went; '' when there were none."""
    fast, plain = RAN["fast"] - before["fast"], RAN["plain"] - before["plain"]
    if not (fast or plain):
        return ""
    return f", {fast} of {fast + plain} edits on the fast kernel" + (", the others on the plain path, which is slower" if plain else "")


def run(kind, original, fast, plain):
    """The edit, through the kernel where it can run, else through plain(). `fast` is None where it cannot. Both give (q, ...)."""
    made = _tried(kind, original, fast, plain) if fast else None
    RAN["fast" if made else "plain"] += 1
    return made or plain()


def _tried(kind, original, fast, plain):
    """fast()'s answer, or None where the plain steps have to do it. The first call of a kind is held against plain(): a kernel that fails,
    or whose edit is another one, stays off until the backend restarts."""
    try:
        made = fast()
        if kind in _checked:
            return made
        right = plain()
        edit = (right[0].float() - original.float()).abs().mean()
        off = (made[0].float() - right[0].float()).abs().mean()
        if not bool(off <= .02 * edit):
            quant._turn_off(NAME, f"its {kind} edit is off by {float(off):.3g} where the edit is {float(edit):.3g}")
            return None
        _checked.add(kind)
        return made
    except Exception as exc:                     # noqa: BLE001 -- the plain steps give the same clip, only slower
        quant._turn_off(NAME, f"{type(exc).__name__}: {str(exc)[:200]}")
        return None
