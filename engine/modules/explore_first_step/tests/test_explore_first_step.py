"""Seed search on a tiny H3: probes cost one model call each and change nothing in the run's own learning; the judge picks."""

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.explore_first_step import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def rated(n=12):
    rng = np.random.default_rng(0)
    for i in range(n):
        liked = i % 2 == 0
        v = rng.standard_normal(512).astype(np.float32) * 0.1 + (1.0 if liked else -1.0)
        taste.capture("fox", "first_step", {"first": v.astype(np.float16)}, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked" if liked else "disliked")


def generate(learned, count=3, steps=4):
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps, calls, probes, values = RunHooks(), {}, [], [], {}
    run = ModuleRun("explore_first_step", {"candidates": count}, hooks, None, model=model, learned=learned, captures=caps, values=values)
    server.sample(run)
    hooks.add("model_call", lambda call, x, s, *r: (calls.append(hooks.state.probing), call(x, s, *r))[1])
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, seed_search=values["seed_search"])
    return out[0], caps, calls, run


def test_client_needs_a_key_and_sends_rated_rows():
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("explore_first_step", {}, None))
    rated()
    got, cap = part.prepare(learning.PrepareRun("explore_first_step", {}, taste.Handle("fox")))
    assert cap == {} and got["rows"]["d"]["shape"] == [12, 512] and got["frozen"] is False


def test_without_a_judge_nothing_is_probed_and_the_first_step_is_captured():
    out, caps, calls, run = generate({"rows": None, "frozen": False})
    assert calls == [False] * 4 and "first" in caps["explore_first_step"]


def test_search_probes_each_candidate_once_and_keeps_a_valid_run():
    rated()
    got, _ = part.prepare(learning.PrepareRun("explore_first_step", {}, taste.Handle("fox")))
    out, caps, calls, run = generate(got, count=3)
    assert calls.count(True) == 3 and calls.count(False) == 4
    assert torch.isfinite(out).all()
    got["frozen"] = True
    _, _, calls, _ = generate(got, count=3)
    assert calls.count(True) == 0                      # frozen: only the seed you asked for, and no probe to pay for


def test_every_candidate_gets_the_noise_edit_and_the_kept_noise_is_edited_last():
    rated()
    got, _ = part.prepare(learning.PrepareRun("explore_first_step", {}, taste.Handle("fox")))
    values, seen = {}, []
    run = ModuleRun("explore_first_step", {"candidates": 3}, RunHooks(), None, learned=got, values=values, captures={})
    server.sample(run)
    run.hooks.state.payload = {"seed": 5}
    raw = [torch.randn(1, 4, 2, 3, 3), torch.randn(1, 2, 2)]
    edit = lambda n: (seen.append(n[0].clone()), [n[0] + 100.0, n[1]])[1]
    kept = values["seed_search"](raw, edit, lambda cand: torch.randn(1, 4, 2, 3, 3))
    assert len(seen) == 4 and float(kept[0].min()) > 50 and torch.allclose(seen[-1], kept[0] - 100.0, atol=1e-4)      # 3 probes + the kept one, edited last


def test_the_seeds_are_judged_with_the_lora_of_the_first_stage():
    from backend.hooks import Addition
    from engine.modules.two_stage.server import Stages
    model, hooks, used = tiny_h3(blocks=2), RunHooks(), []
    layer = model.denoiser.blocks[0].attn.out_proj

    class Watched(Addition):
        def tensors(self, like):
            used.append(hooks.state.probing)
            return super().tensors(like)
    out, width = layer.weight.shape
    hooks.additions.add(layer, Watched(torch.zeros(2, width), torch.zeros(out, 2), 1.0, stage=1))
    cond = H3Conditioning(torch.randn(1, 4, 48), torch.tensor([1, 1, 1, 1]))
    hooks.state.steps = 3

    def search(raw, edit, probe):
        start = edit(raw)
        probe(start)
        return start
    model.denoise(cond, [torch.Size([1, 8, 3, 8, 8]), torch.Size([1, 6, 2, 5])], 3, torch.linspace(1.0, 0.0, 4), steppers.STEPPERS["euler"], hooks.stepper(),
                  torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, seed_search=search, stages=Stages({"steps": 2, "refine_steps": 1, "size": 0.5, "resize": "bicubic"}, lambda text: None, None, None, None), note=lambda text: None)
    assert used and used[0] is True and False in used and hooks.additions.current != 1
    hooks.close()
