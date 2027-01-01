"""The step that goes past the answer with ideas."""
from types import SimpleNamespace

import pytest
import torch

from engine.modules.ideas import server


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_past_the_answer_with_ideas_light_contrast_and_sound_stay(dtype):
    torch.manual_seed(0)
    own, other = (torch.randn(1, 4, 3, 8, 8) * 2 + shift for shift in (.5, 1.))
    out = server.past(own.to(dtype), other.to(dtype), 2.5)
    dims = (2, 3, 4)
    assert torch.allclose(out.mean(dims), other.mean(dims), atol=.02) and torch.allclose(out.std(dims), other.std(dims), atol=.02)
    flat = lambda t: (t - t.mean(dims, keepdim=True)).flatten()
    along = torch.nn.functional.cosine_similarity
    assert along(flat(out), flat(own), dim=0) < along(flat(other), flat(own), dim=0)            # further away from the prompt alone
    assert torch.isfinite(server.past(own, own * 0 + 1, 3.)).all()                               # an empty picture divides by nothing


@pytest.mark.parametrize("strength", [1.5, 9.])
def test_the_sound_is_the_one_of_the_answer_with_ideas(strength):
    hooks, notes = {}, []
    state = SimpleNamespace(step=0, steps=1, probing=False, reading=False, negative=False, suggesting=False,
                            video_of=lambda t: (t[:, :4], lambda v: torch.cat([v, t[:, 4:]], 1)))
    run = SimpleNamespace(settings={"beside": strength, "beside_steps": 1}, values={"suggested": [(None, None, None)]}, note=notes.append,
                          capture=lambda *a: None, hooks=SimpleNamespace(state=state, add=lambda name, fn: hooks.update({name: fn})))
    server.suggest(run)
    torch.manual_seed(1)
    own, other = torch.randn(1, 5, 2, 4, 4), torch.randn(1, 5, 2, 4, 4)
    out = hooks["model_call"](lambda x, sigma: other if state.suggesting else own, own, None)
    assert torch.equal(out[:, 4:], other[:, 4:])
    assert torch.allclose(out[:, :4], server.past(own[:, :4], other[:, :4], min(strength, server.MOST)))
