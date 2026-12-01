import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.stas import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def test_the_steering_arithmetic_sets_massive_channels_on_the_chosen_rows():
    h = torch.randn(40, 64)
    h[:, 2] *= 200.0                                         # one massive channel
    dims, peaks, ratios, _ = server.ma_dims(h)
    assert dims.tolist() == [2]
    rows = server.target_rows(frames=4, per_frame=10)
    assert rows[:10].tolist() == list(range(10)) and len(rows) < 40
    before = h.clone()
    server.steer(h, rows, dims, peaks, 2.0)
    assert torch.allclose(h[rows, 2].abs(), 2.0 * peaks[0].expand(len(rows)), rtol=1e-4)
    keep = torch.ones(40, dtype=torch.bool)
    keep[rows] = False
    assert torch.equal(h[keep], before[keep])


def generate(learned, steps=5, blocks=6, boost=True):
    model = tiny_h3(blocks=blocks)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps = RunHooks(), {}
    run = ModuleRun("stas", {}, hooks, None, model=model, learned=learned, captures=caps)
    server.sample(run)
    if boost:                                                 # innermost: makes one channel of every block's output massive, so the tiny model has something to steer
        def massive(inner, i, x):
            o = inner(x)
            o[:, 3] = o[:, 3] * 0 + 300.0 * torch.sign(torch.sin(torch.arange(o.shape[0], dtype=o.dtype)) + 0.1)
            return o
        hooks.add("block", massive)
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("stas", {}), run


def test_a_run_reports_what_it_found_and_a_learned_run_keeps_alpha_and_block():
    _, caps, run = generate({"alpha": 2.0, "block": 2, "learn": True})
    assert run.notes[-1].startswith("alpha 2.00 at block 2"), run.notes
    assert float(learning.decode_array(caps["v"])) == 2.0 and int(learning.decode_array(caps["b"])) == 2
    with pytest.raises(ValueError):
        generate({"alpha": 2.0, "block": 99, "learn": False})
    with pytest.raises(ValueError):
        server.sample(ModuleRun("stas", {}, RunHooks(), None))


def test_the_client_draws_alpha_and_needs_a_key_to_learn():
    assert part.prepare(learning.PrepareRun("stas", {"mode": "manual", "alpha": 1.5, "block": 7}, None)) == ({"alpha": 1.5, "block": 7, "learn": False}, {})
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("stas", {"mode": "learned"}, None))
    got, _ = part.prepare(learning.PrepareRun("stas", {"mode": "learned"}, taste.Handle("fox")))
    assert got["learn"] and 0.5 <= got["alpha"] <= 3.0 and got["block"] == 15
