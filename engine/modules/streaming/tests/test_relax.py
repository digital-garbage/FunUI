"""Relax Forcing memory: which frames a new chunk sees, where they are laid, and that the choice reaches the model."""

import torch

from engine.models.h3 import relax, server, stream
from .test_streaming import Fake, manifest, setup


def chunk(n=5, value=0.0):
    return torch.full((1, 24, n, 4, 6), value) + torch.arange(n).view(1, 1, n, 1, 1)


def test_the_first_frames_and_one_from_the_later_middle_are_laid_before_the_latest():
    m = relax.Memory()
    m.add(chunk())
    assert m.blocks(5, 0) == []                                     # the overlap still shows the whole start
    m.add(chunk())
    sink, middle = m.blocks(5, 0)                                   # frames 0 and 1 of the clip, and frame 3 of the five before the overlap
    assert sink["latent"].shape[2] == 2 and m.pick(5) == ([0, 1], 3)
    assert middle["index"] == -4 and middle["phase"] == 3 and sink["index"] == -9
    m.add(chunk(value=10.))
    first, middle = m.blocks(5, 0)
    at = m.pick(5)[1]
    assert 2 + 8 // 2 <= at < 10                                    # the later half of the frames between
    assert middle["index"] == -relax.span(m.where[at])
    assert first["index"] == middle["index"] - 5
    assert middle.get("phase", 0) == m.where[at] % 5


def test_the_middle_frame_is_like_the_start_and_unlike_the_latest():
    m = relax.Memory()
    for _ in range(4):
        m.seen = torch.eye(8)[:1].repeat(5, 1)                     # everything reads like the start
        m.add(chunk())
    m.keys[-1] = torch.eye(8)[1]                                    # the latest reads differently
    found = torch.linspace(9, 14, 5).long().unique()[:-1].tolist()
    m.keys[found[1]] = torch.eye(8)[1]                              # this one is like the latest: not wanted
    m.keys[found[2]] = (torch.eye(8)[0] - torch.eye(8)[1]) / 2 ** .5
    assert m.pick(5)[1] == found[2] and m.compared


def stream_once(monkeypatch, motion):
    Ctx, pushed, saved = setup(monkeypatch, extra={"streaming": {"motion_continuity": motion, "relax": relax.Memory()}})
    server.run(manifest(68), Ctx())
    return [s["blocks"] for s in Fake.seen]


def test_a_streamed_run_shows_the_picked_frames_with_motion_overlap(monkeypatch):
    seen = stream_once(monkeypatch, True)
    assert seen[0] == [] and seen[1] == []
    assert seen[2] == [(-9, 2, False), (-4, 1, False)]
    assert [b[1:] for b in seen[3]] == [(2, False), (1, False)] and seen[3][1][0] in (-1, -4)


def test_a_streamed_run_shows_the_picked_frames_and_the_last_frame_without_overlap(monkeypatch):
    seen = stream_once(monkeypatch, False)
    assert seen[0] == []
    assert [b[1] for b in seen[2]] == [2, 1, 1]
    sink, middle, last = seen[2]
    assert last[0] == -17 + relax.offset(4)                         # the latest frame in its true place
    assert middle[0] < last[0] and sink[0] == middle[0] - 5


def test_the_real_model_is_read_for_the_keys_and_sees_the_memory():
    from backend.hooks import RunHooks
    from backend.sampling import steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 5, 6, 6]), torch.Size([1, 6, 2, 28])]
    memory = relax.Memory()

    def run(keyframes):
        hooks = RunHooks()
        hooks.state.steps = 3
        hooks.add("attention", relax.attention(memory, hooks.state))
        return model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 4), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                             wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, keyframes=keyframes)

    v0, _ = run([])
    assert memory.seen is not None and memory.seen.shape[0] == 5 and torch.isfinite(memory.seen).all()
    for _ in range(3):
        memory.add(v0)
        memory.seen = None
    alone, with_memory = run([])[0], run(memory.blocks(5, 0))[0]
    assert torch.isfinite(with_memory).all() and not torch.allclose(alone, with_memory)


def test_the_switch_reaches_the_run_from_the_settings(monkeypatch):
    import types
    from backend.hooks import RunHooks
    from engine.modules.streaming import server as module
    for motion in (True, False):
        run = types.SimpleNamespace(settings={"enabled": True, "relax": True, "motion_continuity": motion, "older_history": True, "cache": "on"},
                                    values={}, hooks=RunHooks(), note=lambda text: None)
        module.sample(run)
        got = run.values["streaming"]
        assert isinstance(got["relax"], relax.Memory) and got["cache"] is None and "history_cache" not in run.values
        assert got.get("older_count", 0) == 0 and run.hooks.points["attention"]
