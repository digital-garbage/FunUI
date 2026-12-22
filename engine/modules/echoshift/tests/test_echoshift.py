"""EchoShift: the disliked direction leaves a matching frame, the client packs the right clips, a tiny H3 run captures its clip."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.echoshift import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def clip(seed, c=8, t=3, h=6, w=6):
    return torch.randn(c, t, h, w, generator=torch.Generator().manual_seed(seed))


def test_a_frame_that_matches_a_disliked_frame_loses_that_direction():
    bad = clip(1)
    bank = server.Bank([{"latent": bad, "cond": None}], [])
    video = bad.unsqueeze(0).clone()
    out = server.shift(video, bank, 1.0, 0.6)
    unit = torch.nn.functional.normalize(server._frames(bad), dim=-1)
    before = (server._frames(video[0]) * unit).sum(-1)
    after = (server._frames(out[0]) * unit).sum(-1)
    assert (after.abs() < before.abs() * 0.2).all()


def test_an_unlike_clip_and_a_different_size_are_left_alone():
    bank = server.Bank([{"latent": clip(1), "cond": None}], [])
    other = clip(2).unsqueeze(0)
    assert torch.allclose(server.shift(other, bank, 1.0, 0.95), other)
    assert server.shift(clip(2, h=4, w=4).unsqueeze(0), bank, 1.0, 0.6) is None


def bank_rows(key, specs):
    for i, (seed, reward, h) in enumerate(specs):
        lat = clip(seed, h=h, w=h).numpy().astype(np.float16)
        taste.capture(key, part.KIND, {"latent": lat, "cond": np.ones(4, np.float16)}, prompt_id=f"p{i}", keep=part.KEEP, mixed=True)
        taste.rate(f"p{i}", "liked" if reward > 0 else "disliked")


def test_the_client_sends_the_latest_clips_of_the_newest_size_only():
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("echoshift", {}, None))
    bank_rows("fox", [(1, -1, 6), (2, 1, 6), (3, -1, 4), (4, -1, 6)])
    run = learning.PrepareRun("echoshift", {}, taste.Handle("fox"))
    got, cap = part.prepare(run)
    assert cap == {} and len(got["bank"]["neg"]) == 2 and len(got["bank"]["pos"]) == 1
    assert any("left out" in n for n in run.notes)
    bank = server.Bank.from_learned(got["bank"])
    assert bank.negatives[0]["latent"].shape == (8, 3, 6, 6)


def test_a_tiny_h3_run_keeps_its_clip_and_steers_with_a_bank():
    model = tiny_h3(blocks=4)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]

    def go(learned):
        hooks, caps = RunHooks(), {}
        run = ModuleRun("echoshift", {"strength": 1.0, "threshold": 0.3}, hooks, None, model=model, learned=learned, captures=caps,
                        values={"prompt": cond.embeds})
        server.sample(run)
        hooks.state.steps = 4
        out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 5), steppers.STEPPERS["euler"], hooks.stepper(),
                            torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
        return out[0], caps, run

    plain, caps, _ = go({"bank": {"neg": [], "pos": []}})
    assert set(caps["echoshift"]) == {"cond", "latent"}
    assert learning.decode_array(caps["echoshift"]["latent"]).shape == (8, 3, 6, 6)
    bad = plain[0].detach()                                    # the clip it just made, now disliked
    packed = {"dtype": "<f2", "shape": list(bad.shape), "data": __import__("base64").b64encode(bad.half().numpy().tobytes()).decode()}
    steered, _, run = go({"bank": {"neg": [{"latent": packed}], "pos": []}})
    assert not torch.allclose(plain, steered) and "steered" in run.notes[-1]
    with pytest.raises(ValueError):
        server.sample(ModuleRun("echoshift", {}, RunHooks(), None))


def test_clips_of_another_length_count_and_the_runs_own_size_decides(monkeypatch):
    rows = [{"reward": r, "rows": {"latent": np.zeros(s, np.float16)}} for r, s in
            ((-1, (8, 7, 6, 10)), (-1, (8, 3, 6, 10)), (1, (8, 3, 6, 10)), (-1, (8, 3, 4, 4)))]
    handle = SimpleNamespace(key="fox", frozen=False, rows=lambda *a, **k: rows)
    run = learning.PrepareRun("echoshift", {}, handle, size={"width": 160, "height": 96, "length": 22})
    bank = part.prepare(run)[0]["bank"]
    assert len(bank["neg"]) == 2 and len(bank["pos"]) == 1, "both lengths at this size, not the newest clip's other size"
    run = learning.PrepareRun("echoshift", {}, handle, size={"width": 512, "height": 256})
    assert part.prepare(run)[0]["bank"] == {"neg": [], "pos": []} and "none of the 4" in run.notes[0]
