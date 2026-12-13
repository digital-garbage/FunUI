"""VSA on a tiny H3 trained-for-VSA stand-in: cube tiling, the coarse branch, dense early steps, and the plan's bookkeeping."""

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3 import dit
from engine.models.h3 import sampling as S
from engine.models.h3.server import H3
from engine.models.h3.tests.test_training_step import TINY, randomize
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.sla import server, vsa

ck = pytest.importorskip("comfy_kitchen")


def model(gate=True):
    net = dit.MiniMaxH3Model(**{**TINY, "num_layers": 2, "gate_compress": gate, "num_attention_heads": 1, "attention_head_dim": 128}, dtype=torch.float32)
    randomize(net)
    net.requires_grad_(False).eval()
    m = H3.__new__(H3)
    m.denoiser = net
    m.sampling = S.ModelSamplingAV(shift=net.sigma_shift_video, audio_shift=net.sigma_shift_audio)
    return m


def run(m, enabled=True, **settings):
    hooks, notes = RunHooks(), []
    if enabled:
        r = ModuleRun("sla", {"enabled": True, "method": "vsa", "min_seq_len": 0, "dense_steps": "", "sparsity": 0.5, **settings}, hooks, None, model=m)
        r.note = notes.append
        server.sample(r)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 6, 16, 16]), torch.Size([1, 6, 2, 5])]
    hooks.state.steps = 5
    video, _ = m.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, 6), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                         wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return video, notes


def test_the_plan_puts_the_video_in_cubes_of_64_and_every_row_has_one_place():
    m = model()
    layout = dit.PackedLayout(4, 6, 16, 16, 2)
    plan = vsa.plan_of(layout, torch.device("cpu"))
    assert plan["n"] % 64 == 0 and plan["src"].numel() == plan["n"]
    live = plan["src"][plan["src"] >= 0]
    assert live.numel() == layout.seq_len and torch.equal(live.sort().values, torch.arange(layout.seq_len))
    assert torch.equal(plan["src"][plan["inv"]], torch.arange(layout.seq_len))
    assert int(plan["block_len"].sum()) == layout.seq_len and plan["n_prefix"] >= 1


def test_the_first_steps_run_normally_and_later_ones_go_through_the_cubes():
    plain, _ = run(model(), enabled=False)
    video, notes = run(model())
    assert torch.isfinite(video).all() and not torch.allclose(video, plain, atol=1e-4)
    assert any(n.startswith("on: vsa") for n in notes) and any("VSA:" in n and "sparse calls" in n for n in notes), notes


def test_a_model_without_the_trained_layers_runs_without_the_coarse_branch_and_says_so():
    video, notes = run(model(gate=False))
    assert torch.isfinite(video).all() and any("no coarse branch" in n for n in notes), notes


def test_without_the_kernel_package_the_job_says_so(monkeypatch):
    monkeypatch.setattr(vsa, "ck_module", lambda: None)
    with pytest.raises(ValueError, match="compiled kernel package"):
        server.resolve({"method": "vsa"}, [])
