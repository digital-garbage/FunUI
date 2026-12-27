"""Mix Forcing streaming: the window of kept chunks, the turn of their keys on the timeline, the attention rules and a tiny H3 run."""

import types

import torch
import torch.nn.functional as F

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3 import mixforcing as M, server as h3server, stream
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.streaming import server


def test_the_window_keeps_the_last_chunks_and_turns_them_when_it_slides():
    turned = []
    cache = M.MixCache(2, rotate=lambda k, frames: (turned.append(frames), k + frames)[1])
    for i in range(4):
        cache.ready_for(i)
        cache.pending = {0: (torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))}
        cache.commit(i, M.place(i, cache.keep))
    cache.ready_for(4)
    assert cache.chunks == [2, 3] and cache.at == {2: 0, 3: 17}, "the window is the last two, in front of the new chunk at 34"
    assert [c for c, _, _ in cache.blocks[0]] == [2, 3]
    assert all(f == -17 for f in turned), "each slide moves the kept keys one chunk back"


def test_a_turn_on_the_time_axis_adds_up_and_keeps_relative_scores():
    model = tiny_h3(blocks=1)
    turn = M.time_rotation(model.denoiser)
    head = model.denoiser.blocks[0].attn.head_dim
    g = torch.Generator().manual_seed(1)
    k = torch.randn(1, 2, 5, head, generator=g)
    q = torch.randn(1, 2, 5, head, generator=g)
    assert torch.allclose(turn(turn(k, 17), 34), turn(k, 51), atol=1e-5)
    assert torch.allclose(turn(k, 0), k)
    a = (turn(q, 40) * turn(k, 23)).sum(-1)
    b = (turn(q, 17) * k).sum(-1)
    assert torch.allclose(a, b, atol=1e-4), "only the distance between rows matters"


def test_prompt_and_reference_rows_see_only_their_own_kind():
    layout = types.SimpleNamespace(segments=[(0, 3, "text"), (3, 5, "ref_img"), (5, 9, "audio"), (9, 15, "video")])
    cache = M.MixCache(2)
    attend = M.attention(cache)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, 15, 8, generator=g) for _ in range(3))
    out = attend(None, q, k, v, {"layout": layout, "block_index": 0})
    assert torch.allclose(out[:, :, :3], F.scaled_dot_product_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3]), atol=1e-6)
    assert torch.allclose(out[:, :, 3:5], F.scaled_dot_product_attention(q[:, :, 3:5], k[:, :, 3:5], v[:, :, 3:5]), atol=1e-6)
    assert torch.allclose(out[:, :, 5:], F.scaled_dot_product_attention(q[:, :, 5:], k, v), atol=1e-6)
    cache.capturing = True
    attend(None, q, k, v, {"layout": layout, "block_index": 0})
    assert cache.pending[0][0].shape[2] == 10, "a commit keeps the chunk's sound and picture rows"
    cache.capturing = False
    cache.commit(0, 0)
    cache.live = True
    out2 = attend(None, q, k, v, {"layout": layout, "block_index": 0})
    assert torch.allclose(out2[:, :, :5], out[:, :, :5]) and not torch.allclose(out2[:, :, 5:], out[:, :, 5:]), "only the chunk sees the kept one"


def test_a_tiny_h3_streams_two_chunks_with_the_kept_first_one():
    model = tiny_h3(blocks=2)
    hooks = RunHooks()
    run = ModuleRun("streaming", {"enabled": True, "mode": "mix", "mix_history": 12}, hooks, types.SimpleNamespace(), model=model)
    server.sample(run)
    cache = run.values["streaming"]["mix"]
    assert cache is not None and run.values["streaming"]["cache"] is None
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 5, 6, 6]), torch.Size([1, 6, 2, 28])]
    sigmas = torch.linspace(1.0, 0.0, 4)

    def chunk(i):
        cache.ready_for(i)
        cache.live = bool(cache.at)
        hooks.state.steps = 3
        out = model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                            state=hooks.state, run_hooks=hooks, layout_extra={"target_shift": M.place(i, cache.keep), "fix_t": True})
        cache.live = False
        return out

    v0, a0 = chunk(0)
    cache.capturing = True
    model.read_clean(cond, v0, a0, torch.device("cpu"), run_hooks=hooks, state=hooks.state, layout_extra={"target_shift": 0, "fix_t": True})
    cache.capturing = False
    cache.commit(0, 0)
    assert cache.bytes() > 0 and len(cache.blocks) == 2
    v1, a1 = chunk(1)
    assert torch.isfinite(v1).all() and torch.isfinite(a1).all()
    cache.clear()
    alone, _ = chunk(1)
    assert not torch.allclose(v1, alone), "the kept chunk changes the next one"


def test_the_chunk_loop_places_each_chunk_keeps_the_reference_and_reads_each_finished_one(monkeypatch):
    from engine.modules.streaming.tests.test_streaming import Fake, setup, manifest
    reads = []
    Fake.read_clean = lambda self, cond, v, a, device, **kw: reads.append((cond, kw.get("layout_extra"), kw.get("refs")))
    mix = M.MixCache(1)
    seen = []
    real = Fake.denoise
    Fake.denoise = lambda self, *a, **kw: (seen.append(kw.get("layout_extra")), real(self, *a, **kw))[1]
    try:
        Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"history": 2, "anchor": True, "every": 1, "mix": mix, "continue_wording": True}})
        h3server.run(manifest(40), Ctx())
    finally:
        Fake.denoise = real
        del Fake.read_clean
    assert [e["target_shift"] for e in seen] == [0, 17, 17] and all(e["fix_t"] for e in seen), "with one kept chunk the window slides at once"
    assert [r[1]["target_shift"] for r in reads] == [0, 17], "each finished chunk but the last is read where it was made"
    assert all(s["blocks"] == [] for s in Fake.seen), "the finished chunks are kept keys, never condition rows"
    assert [s["cond"] for s in Fake.seen] == ["enc:p"] * 3, "one plain prompt per chunk, no lead-in"


def test_a_full_card_lets_the_oldest_kept_chunks_go_first():
    cache = M.MixCache(12)
    room = {"left": 10 ** 12}
    cache.room = lambda: room["left"]
    for i in range(3):
        cache.ready_for(i)
        cache.pending = {0: (torch.zeros(1, 1, 4, 1), torch.zeros(1, 1, 4, 1))}
        cache.commit(i, M.place(i, cache.keep))
    assert cache.chunks == [0, 1, 2] and cache.dropped == 0
    room["left"] = 0
    cache.ready_for(3)
    cache.pending = {0: (torch.zeros(1, 1, 4, 1), torch.zeros(1, 1, 4, 1))}
    cache.commit(3, M.place(3, cache.keep))
    assert cache.chunks == [3] and cache.dropped == 3, "the newest one always stays"


def test_the_window_follows_the_chunk_length():
    assert M.place(3, 12, 9) == 27 and M.place(20, 4, 9) == 36
    cache = M.MixCache(2, rotate=lambda k, frames: k + frames, frames=9)
    assert cache.frames == 9


def test_weighted_words_keep_their_weight_with_kept_chunks():
    layout = types.SimpleNamespace(segments=[(0, 3, "text"), (3, 15, "video")])
    cache = M.MixCache(2)
    attend = M.attention(cache)
    q, k, v = torch.randn(3, 1, 2, 15, 8, generator=torch.Generator().manual_seed(0))
    cache.capturing = True
    attend(None, q, k, v, {"layout": layout, "block_index": 0})
    cache.capturing = False
    cache.commit(0, 0)
    cache.live = True
    bias = torch.zeros(1, 1, 1, 15)
    bias[..., 1] = 2.0
    out = attend(None, q, k, v, {"layout": layout, "block_index": 0, "key_bias": bias})
    keys, values = (torch.cat([x[:, :, :3], x[:, :, 3:], x[:, :, 3:]], dim=2) for x in (k, v))
    want = F.scaled_dot_product_attention(q[:, :, 3:], keys, values, attn_mask=F.pad(bias, (0, 12)))
    assert torch.allclose(out[:, :, 3:], want, atol=1e-6)
    assert torch.allclose(out[:, :, :3], F.scaled_dot_product_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3], attn_mask=bias[..., :3]), atol=1e-6)
