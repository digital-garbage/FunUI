"""The fast last stage of the LTX 2.5 decoder: strips, halos and order of work against the plain path, with the GPU kernels stood in
for by plain torch, and the kernels themselves through Triton's compiler."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("comfy_kitchen")
from engine.models.ltx import fast_stage  # noqa: E402
from engine.models.ltx.diffusion_decoder import DiffusionDecoder  # noqa: E402

CONFIG = {"stage_channels": [128] * 5, "stage_depths": [1, 1, 1, 1, 2], "head_dim": 64, "patch_size": 4,
          "stage_kernels": [[3, 3, 3]] * 4 + [[5, 5, 5]], "stage5_kernel": [5, 5, 5],
          "upsamples": [[[1, 2, 2], 1], [[2, 1, 1], 1], [[2, 2, 2], 1], [[2, 2, 2], 1]], "t_emb_dim": 32}


class Plain:
    """What each kernel is documented to do."""

    @staticmethod
    def norm_slab(x, halo, weight, scale, shift, out, start, eps):
        part = x[:, :, :, start:start + out.shape[3]].clone()
        if halo is not None:
            part[:, :, :, :halo.shape[3]] = halo
        out.copy_(F.rms_norm(part, (x.shape[-1],), weight, eps) * (1 + scale) + shift)

    @staticmethod
    def split_and_turn(qkv, q_weight, k_weight, tables, q, k, v, start, scale, eps):
        t, h, ext, d = *q.shape[1:4], q.shape[-1]
        q_in, k_in, v_in = (p.reshape(q.shape) for p in qkv.chunk(3, dim=-1))
        cos, sin = (torch.cat((a[:t, None, None].expand(t, h, ext, -1), b[None, :h, None].expand(t, h, ext, -1),
                               c[None, None, start:start + ext].expand(t, h, ext, -1)), -1)[None, :, :, :, None]
                    for a, b, c in (tables[::2], tables[1::2]))
        for source, weight, target in ((F.rms_norm(q_in, (d,), q_weight, eps) * scale, None, q),
                                       (F.rms_norm(k_in, (d,), k_weight, eps), None, k)):
            even, odd = source[..., ::2], source[..., 1::2]
            target.copy_(torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2))
        v.copy_(v_in)

    @staticmethod
    def cube_na3d(q, k, v, window, scale, q_w_start, q_w_end):
        import comfy_kitchen
        return comfy_kitchen.na3d(q, k, v, list(window), None, scale)[:, :, :, q_w_start:q_w_end]

    @staticmethod
    def norm_flat(x, weight, scale, shift, out, eps):
        out.copy_(F.rms_norm(x, (x.shape[-1],), weight, eps) * (1 + scale) + shift)

    @staticmethod
    def gate(pairs, out):
        a, b = pairs.chunk(2, dim=-1)
        out.copy_(F.silu(a) * b)


@pytest.fixture
def decoder():
    made = DiffusionDecoder(CONFIG).eval().requires_grad_(False)
    g = torch.Generator().manual_seed(0)
    for name, p in made.named_parameters():
        p.data = 0.5 + torch.rand(p.shape, generator=g) if p.dim() == 1 and "norm" in name else 0.05 * torch.randn(p.shape, generator=g)
    return made


@pytest.mark.parametrize("room,count", [(1 << 62, 1), (0, 4), (200_000_000, None)])
def test_the_fast_stage_paints_the_same_picture(decoder, monkeypatch, room, count):
    latent = torch.randn(1, 128, 2, 2, 8, generator=torch.Generator().manual_seed(1))
    want = decoder(latent)
    monkeypatch.setattr(fast_stage, "kernels", lambda: Plain)
    monkeypatch.setattr(fast_stage, "usable", lambda x, head: True)
    monkeypatch.setattr(fast_stage, "free_room", lambda device: room)
    monkeypatch.setattr(fast_stage, "TOKENS_AT_ONCE", 4096)
    if count:
        assert len(fast_stage.strips(64, 5, 9 * 16 * 64 * 128 * 4, room * 0.8)) == count
    got = decoder(latent)
    assert not decoder.slow_because and want.abs().max() > 0.05
    assert (got - want).abs().max() <= 1e-4 * want.abs().max()


def test_strips_cover_the_picture_and_use_the_room():
    for width in (3, 16, 31, 40, 192, 320):
        for room in (0, 10 ** 8, 10 ** 12):
            found = fast_stage.strips(width, 11, 10 ** 9, room)
            assert found[0][0] == 0 and found[-1][1] == width and all(a[1] == b[0] for a, b in zip(found, found[1:]))
            assert len(found) == 1 or min(b - a for a, b in found) >= 11
    assert len(fast_stage.strips(192, 11, 10 ** 9, 6 * 10 ** 9)) == 1


def test_kernels_that_fail_leave_the_plain_path_in_charge(decoder, monkeypatch):
    latent = torch.randn(1, 128, 1, 2, 2, generator=torch.Generator().manual_seed(1))
    want = decoder(latent)

    class Broken(Plain):
        @staticmethod
        def gate(pairs, out):
            raise RuntimeError("no compiler")

    monkeypatch.setattr(fast_stage, "kernels", lambda: Broken)
    monkeypatch.setattr(fast_stage, "usable", lambda x, head: True)
    assert torch.equal(decoder(latent), want) and "no compiler" in decoder.slow_because
    assert not decoder.fast(latent)


def test_out_of_memory_reaches_the_caller(decoder, monkeypatch):
    class Full(Plain):
        @staticmethod
        def norm_slab(*a):
            raise torch.OutOfMemoryError("full")

    monkeypatch.setattr(fast_stage, "kernels", lambda: Full)
    monkeypatch.setattr(fast_stage, "usable", lambda x, head: True)
    with pytest.raises(torch.OutOfMemoryError):
        decoder(torch.randn(1, 128, 1, 2, 2))
    assert not decoder.slow_because


def test_the_fast_stage_asks_for_less_room(decoder, monkeypatch):
    latent = torch.zeros(1, 128, 1, 2, 2)
    assert decoder.bytes_per_pixel(latent) == 340
    monkeypatch.setattr(fast_stage, "usable", lambda x, head: x.shape[-1] == 128)
    assert decoder.bytes_per_pixel(latent) == 150
    decoder.slow_because = "no compiler"
    assert decoder.bytes_per_pixel(latent) == 340


def test_a_processor_or_full_precision_takes_the_plain_path():
    assert not fast_stage.usable(torch.zeros(1, 1, 1, 1, 256), 64)


def test_the_kernels_compile_for_the_released_layout(monkeypatch):
    """Every launcher with the 2.5 file's sizes, compiled for a current card but not run: this needs no card."""
    pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver, jit

    class Card:
        get_current_device = staticmethod(lambda: 0)
        get_current_stream = staticmethod(lambda device=None: 0)
        get_current_target = staticmethod(lambda: GPUTarget("cuda", 120, 32))

    real, compiled = jit.JITFunction.run, []

    def only_compile(self, *args, grid, warmup, **kw):
        compiled.append(self.__name__)
        return real(self, *args, grid=grid, warmup=True, **kw)

    monkeypatch.setattr(jit.JITFunction, "run", only_compile)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: torch.no_grad())
    monkeypatch.setattr(driver, "_active", Card())
    kernels = fast_stage.kernels()
    flat = lambda *shape: torch.zeros(shape, dtype=torch.bfloat16)
    x, slab, row = flat(1, 12, 16, 32, 256), flat(1, 12, 16, 21, 256), flat(256)
    kernels.norm_slab(x, None, row, row, row, slab, 0, 1e-6)
    kernels.norm_slab(x, flat(1, 12, 16, 5, 256), row, row, row, slab, 11, 1e-6)
    heads = [flat(1, 12, 16, 21, 4, 64) for _ in range(3)]
    tables = fast_stage.turn_tables((12, 16, 32), 64, "cpu")
    kernels.split_and_turn(flat(1, 12, 16, 21, 768), flat(64), flat(64), tables, *heads, 11, 0.125, 1e-6)
    assert kernels.cube_na3d(*heads, (11, 11, 11), scale=1.0, q_w_start=5, q_w_end=21).shape == (1, 12, 16, 16, 4, 64)
    kernels.norm_flat(flat(64, 256), row, row, row, flat(64, 256), 1e-6)
    kernels.gate(flat(64, 2048), flat(64, 1024))
    assert len(compiled) == 6
