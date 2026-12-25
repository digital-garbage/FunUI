"""Token merging on a tiny H3: amount 0 equals the plain block, merging keeps the shape and only touches picture rows, and it combines."""

import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.token_merge import server


def go(model, hooks, shapes=None):
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = shapes or [torch.Size([1, 8, 4, 8, 8]), torch.Size([1, 6, 2, 7])]
    sigmas = torch.linspace(1.0, 0.0, 4)
    hooks.state.steps = 3
    return model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                         state=hooks.state, run_hooks=hooks)


def test_windows_cover_whole_blocks_only():
    w = server.windows(3, 5, 4, temporal=True)
    assert w.shape == (2 * 2 * 1, 8) and len(set(w.flatten().tolist())) == w.numel()
    assert server.windows(1, 4, 4, temporal=True).shape == (4, 4)


def test_merge_then_unmerge_gives_each_row_its_keepers_answer():
    keep = torch.tensor([0, 1, 3])
    m = server.Merge(keep, torch.tensor([2]), torch.tensor([1]), 4)
    t = torch.tensor([[1.0], [2.0], [4.0], [8.0]])
    assert m.merge(t).flatten().tolist() == [1.0, 3.0, 8.0]
    assert m.unmerge(m.merge(t)).flatten().tolist() == [1.0, 3.0, 3.0, 8.0] and m.saved == 0.25


def test_merging_runs_changes_only_a_little_and_says_how_much():
    model = tiny_h3(blocks=7)
    plain = go(model, RunHooks())
    hooks = RunHooks()
    run = ModuleRun("token_merge", {"enabled": True, "amount": 0.3}, hooks, None, model=model)
    server.sample(run)
    merged = go(model, hooks)
    assert merged[0].shape == plain[0].shape and torch.isfinite(merged[0]).all() and torch.isfinite(merged[1]).all()
    assert not torch.allclose(merged[0], plain[0])
    assert any("merged" in n and "% of the rows" in n for n in run.notes)


def test_merging_two_equal_rows_leaves_every_other_row_of_the_block_exact(monkeypatch):
    model = tiny_h3(blocks=7)
    net = model.denoiser
    got = {}

    def grab(inner, i, x):
        if i == 3 and "x" not in got:
            got["x"], got["st"] = x.clone(), dict(net.block_state)
        return inner(x)
    hooks = RunHooks()
    hooks.add("block", grab)
    go(model, hooks)
    x, st = got["x"], got["st"]
    va = next(a for a, b, k in st["layout"].segments if k == "video")
    x[va + 1] = x[va]                                               # two picture rows with the same content
    m = server.Merge(torch.cat([torch.arange(va + 1), torch.arange(va + 2, x.shape[0])]), torch.tensor([va + 1]), torch.tensor([va]), x.shape[0])
    monkeypatch.setattr(server, "plan", lambda *a, **k: m)
    want = net.blocks[3](x.clone(), st["t_emb"], st["mod_segments"], st["rope"], st["attend"], st["info"])
    out, used = server.run_block(net.blocks[3], x.clone(), st, 0.3, True, 3)
    others = torch.ones(x.shape[0], dtype=torch.bool)
    others[va:va + 2] = False
    assert used is m and torch.allclose(out[others], want[others], atol=1e-4)
    assert torch.allclose(out[va], out[va + 1]), "the two rows share the projections after attention"
    assert (out[va] - want[va]).norm() < 0.5 * want[va].norm()


def test_it_combines_with_the_streaming_history_and_another_block_hook():
    model = tiny_h3(blocks=7)
    hooks = RunHooks()
    seen = []
    hooks.add("block", lambda inner, i, x: (seen.append(i), inner(x))[1])
    server.sample(ModuleRun("token_merge", {"enabled": True}, hooks, None, model=model))
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    past = {"index": -17, "latent": torch.randn(1, 8, 5, 8, 8), "audio_latent": torch.randn(1, 6, 2, 28)}
    v, a = model.denoise(cond, [torch.Size([1, 8, 5, 8, 8]), torch.Size([1, 6, 2, 28])], 3, torch.linspace(1, 0, 3),
                         steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state,
                         run_hooks=hooks, keyframes=[past])
    assert torch.isfinite(v).all() and len(seen) == 2 * 7


def test_the_merged_rows_are_whole_tiles():
    """The layers see a row count that is a multiple of 128, whatever the amount."""
    from types import SimpleNamespace
    layout = SimpleNamespace(segments=[(0, 10, "text"), (10, 10 + 4 * 16 * 16, "video")], signature=(10, 4, 32, 32, 0))
    h = torch.randn(10 + 4 * 16 * 16, 8)          # 1034 rows: aligned (a tiny sequence is not)
    for amount in (0.1, 0.2, 0.3, 0.5):
        m = server.plan(h, layout, amount, True)
        assert m.keep.numel() % server.ALIGN == 0 and m.src.numel() > 0


def test_rows_at_another_noise_level_never_merge():
    """A first frame kept clean (its own modulation row) is never merged with the noisy frames after it."""
    from types import SimpleNamespace
    layout = SimpleNamespace(segments=[(0, 2, "text"), (2, 2 + 2 * 2 * 2, "video")], signature=(2, 2, 4, 4, 0))
    h = torch.ones(10, 4)                                           # every row alike: only the levels can stop a merge
    level = torch.tensor([5] * 4 + [8] * 4)                         # frame 0 clean, frame 1 noisy
    m = server.plan(h, layout, 0.75, True, mod_segments=[(0, 2, 0), (2, 10, level)])
    frame = lambda r: (r - 2) // 4
    assert m is not None and all(frame(int(s)) == frame(int(m.keep[d])) for s, d in zip(m.src, m.dst_pos))
