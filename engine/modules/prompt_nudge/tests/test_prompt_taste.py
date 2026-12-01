"""Taste prompt nudge and Taste slider on a tiny H3: rated pooled prompts go from the client, the words (or the picture) move late."""

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, prompt_taste, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.prompt_nudge import server as nudge
from engine.modules.score_slider import server as slider


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def rate(n_liked=4, n_disliked=3):
    rng = np.random.default_rng(0)
    for i in range(n_liked + n_disliked):
        liked = i < n_liked
        v = rng.standard_normal(48).astype(np.float32) * 0.1 + (1.0 if liked else -1.0)
        taste.capture("fox", prompt_taste.KIND, {"pooled": v.astype(np.float16)}, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked" if liked else "disliked")


def generate(module, learned, settings, steps=6):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps, calls = RunHooks(), {}, []
    run = ModuleRun("x", settings, hooks, None, model=model, learned=learned, captures=caps, values={"prompt": cond.embeds})
    module.sample(run)
    hooks.add("model_call", lambda call, x, s, *r: (calls.append(1), call(x, s, *r))[1])      # innermost: counts the real model calls
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("x", {}), run, len(calls)


def test_the_client_sends_rated_prompts_and_needs_a_key():
    with pytest.raises(LookupError):
        prompt_taste.prepare(learning.PrepareRun("prompt_nudge", {}, None))
    rate()
    got, cap = prompt_taste.prepare(learning.PrepareRun("prompt_nudge", {}, taste.Handle("fox")))
    assert cap == {} and got["rows"]["d"]["shape"] == [7, 48]


def test_the_nudge_moves_the_picture_once_three_liked_clips_exist_and_keeps_the_prompt_of_the_run():
    empty = {"rows": None}
    plain, caps, run, _ = generate(nudge, empty, {"strength": 0.1})
    assert set(caps) == {"pooled"} and "needs 3 liked" in run.notes[-1]
    rate()
    learned, _ = prompt_taste.prepare(learning.PrepareRun("prompt_nudge", {}, taste.Handle("fox")))
    steered, _, run, _ = generate(nudge, learned, {"strength": 0.1})
    assert not torch.allclose(plain, steered) and "nudged the words" in run.notes[-1]
    zero, _, run0, _ = generate(nudge, learned, {"strength": 0.0})
    assert torch.allclose(plain, zero) and "learning only" in run0.notes[-1]


def test_the_slider_costs_two_extra_passes_per_late_step_and_leans_the_picture():
    rate()
    learned, _ = prompt_taste.prepare(learning.PrepareRun("score_slider", {}, taste.Handle("fox")))
    plain, _, _, calls_plain = generate(slider, {"rows": None}, {"strength": 1.0})
    leaned, _, run, calls = generate(slider, learned, {"strength": 1.0})
    assert not torch.allclose(plain, leaned) and calls > calls_plain and (calls - calls_plain) % 2 == 0
    assert "eta 1" in run.notes[-1]
    with pytest.raises(ValueError):
        slider.sample(ModuleRun("score_slider", {}, RunHooks(), None))
