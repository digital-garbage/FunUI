"""The card's steering kernels, their code run program by program on the CPU: the same edit as the plain steps, and off when it is not."""

import importlib
import sys
import types

import pytest
import torch

from backend import quant
from engine.modules.attention_steering import fast, ltx, server

DIMS = 32


class Pointer:
    def __init__(self, numbers, at=0):
        self.numbers, self.at = numbers, at
        self.dtype = types.SimpleNamespace(element_ty=numbers.dtype)

    def __add__(self, by):
        return Pointer(self.numbers, self.at + by)

    def __sub__(self, by):
        return Pointer(self.numbers, self.at - by)


def _load(pointer, mask=None, other=None):
    at = torch.as_tensor(pointer.at)
    if mask is None:
        return pointer.numbers[at]
    return torch.where(mask, pointer.numbers[torch.where(mask, at, 0)], torch.tensor(other, dtype=pointer.numbers.dtype))


def _store(pointer, value, mask=None):
    at = torch.as_tensor(pointer.at)
    if mask is None:
        pointer.numbers[at] = value
    else:
        mask = mask.expand_as(at)
        pointer.numbers[at[mask]] = value[mask]


@pytest.fixture
def kernels(monkeypatch):
    """kernels.py on a stand-in for Triton that runs one program after another."""
    here = {}

    class Kernel:
        def __init__(self, code):
            self.code = code

        def __getitem__(self, grid):
            def launch(*args, num_warps=None, **constants):
                flat = [Pointer(a.as_strided((a.untyped_storage().nbytes() // a.element_size(),), (1,), 0), a.storage_offset())
                        if torch.is_tensor(a) else a for a in args]
                for here[0] in range(grid[0]):
                    for here[1] in range(grid[1]):
                        self.code(*flat, **constants)
            return launch

    language = types.ModuleType("triton.language")
    either = lambda pick: lambda a, b: pick(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))      # noqa: E731
    for name, value in dict(constexpr=int, float32=torch.float32, int32=torch.int32, int64=torch.int64, arange=torch.arange, sqrt=torch.sqrt, abs=torch.abs,
                            where=torch.where, load=_load, store=_store, program_id=lambda axis: torch.tensor(here[axis]),
                            sum=lambda x, axis: x.sum(axis), minimum=either(torch.minimum), maximum=either(torch.maximum)).items():
        setattr(language, name, value)
    triton = types.ModuleType("triton")
    triton.jit, triton.language = Kernel, language
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    name = "engine.modules.attention_steering.kernels"
    monkeypatch.setitem(sys.modules, name, None)                          # so that this stand-in import is forgotten afterwards
    monkeypatch.delitem(sys.modules, name)
    made = importlib.import_module(name)
    monkeypatch.setattr(importlib.import_module("engine.modules.attention_steering"), "kernels", made, raising=False)
    monkeypatch.setattr(fast, "usable", lambda q, k: fast.NAME not in quant._BROKEN)
    monkeypatch.setattr(fast, "_checked", set())
    return made


def rows(count, seed, heads=3, turned=False, dtype=torch.bfloat16):
    """[1, heads, rows, DIMS]; `turned`: heads and rows swapped in memory, as SLA and the plain attention hand them over."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, count, heads, DIMS, generator=g).to(dtype) * 2
    return x.transpose(1, 2) if turned else x.transpose(1, 2).contiguous()


def layout(frames, per):
    return types.SimpleNamespace(segments=[(0, 9, "text"), (9, 9 + frames * per, "video"), (9 + frames * per, 20 + frames * per, "audio")],
                                 signature=(0, frames, 1, per, 0))


def both(monkeypatch, work):
    made = work()
    with monkeypatch.context() as patch:
        patch.setattr(fast, "usable", lambda q, k: False)
        return made, work()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("prompt, temporal, limit", [(-.19, -.09, None), (.5, 0., 9.), (0., 1., 9.), (3., -3., 40.)])
def test_h3_steering_is_the_same_on_the_kernel(kernels, monkeypatch, prompt, temporal, limit, turned, dtype):
    q, k = rows(20 + 4 * 17, 1, turned=turned, dtype=dtype), rows(20 + 4 * 17, 2, turned=turned, dtype=dtype)
    k[:, :, 9 + 17:9 + 20] = k[:, :, 9:12]                                # rows that did not change since the frame before are left alone
    stats = []

    def work():
        stats.append({"rows": [], "skips": {}})
        return server.steer(q, k, layout(4, 17), prompt, temporal, stats[-1], limit)

    was, calls = q.clone(), []
    monkeypatch.setattr(quant, "_turn_off", lambda *a: calls.append(a))
    (quick, plain) = both(monkeypatch, work)
    assert not calls and fast._checked == {"H3"} and torch.equal(q, was)
    torch.testing.assert_close(quick, plain, rtol=1e-3, atol=1e-3)
    assert not torch.equal(plain, q) and torch.equal(quick[:, :, :9 + 17], q[:, :, :9 + 17]) and torch.equal(quick[:, :, 9 + 68:], q[:, :, 9 + 68:])
    (_, n, a), (_, m, b) = stats[0]["rows"][0], stats[1]["rows"][0]
    assert n == m == 3 * 3 * 17 and a.tolist() == b.tolist() and 0 < b[2] < n


@pytest.mark.parametrize("beside", [0, 5])
def test_ltx_steering_is_the_same_on_the_kernel(kernels, monkeypatch, beside):
    q, k = rows(4 * 17 + beside, 1), rows(4 * 17 + beside, 2)
    k[:, :, 17:20] = k[:, :, :3]
    before = fast.RAN.copy()
    quick, plain = both(monkeypatch, lambda: ltx.toward_previous(q, k, 4, .7, 4 * 17))
    assert fast._checked == {"LTX"} and not quant._TURNED_OFF
    assert fast.said(before) == ", 1 of 2 edits on the fast kernel, the others on the plain path, which is slower" and fast.said(fast.RAN.copy()) == ""
    torch.testing.assert_close(quick, plain, rtol=1e-3, atol=1e-3)
    assert not torch.equal(plain, q) and torch.equal(quick[:, :, 68:], q[:, :, 68:])


def test_a_kernel_that_fails_or_does_something_else_gives_way_to_the_plain_steps(kernels, monkeypatch):
    q, k = rows(20 + 68, 1), rows(20 + 68, 2)
    work = lambda: server.steer(q, k, layout(4, 17), .5, .5)              # noqa: E731
    real, tried = kernels.steer, []

    def wrong(*a):
        tried.append(1)
        out, counts = real(*a)
        return out + .1, counts

    def broken(*a):
        tried.append(1)
        raise RuntimeError("no such kernel")

    for bad in (wrong, broken):
        quant._BROKEN.discard(fast.NAME)
        monkeypatch.setattr(kernels, "steer", bad)
        quick, plain = both(monkeypatch, work)
        assert torch.equal(quick, plain) and fast.NAME in quant._BROKEN and fast.NAME in quant.turned_off_report()
        work()
    assert len(tried) == 2, "it is not tried again"
    quant._BROKEN.discard(fast.NAME)
    monkeypatch.setattr(kernels, "steer", lambda *a: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory")))
    quick, plain = both(monkeypatch, work)
    assert torch.equal(quick, plain) and fast.NAME not in quant._BROKEN, "a full card is no reason to give the kernel up"
