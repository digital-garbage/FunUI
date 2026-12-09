import json
import types
import contextlib

import pytest
import torch
from safetensors.torch import save_file

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.few_step.anyflow import head, server

BASES = 8


def make_file(tmp_path, name="anyflow.safetensors", steps="4", scale="0.5", extra=None, trunk=True):
    g = torch.Generator().manual_seed(3)
    t = {}
    if trunk:
        t["transformer_blocks.0.attn.to_out.0.lora_A.weight"] = torch.randn(2, 64, generator=g) * 0.1
        t["transformer_blocks.0.attn.to_out.0.lora_B.weight"] = torch.randn(64, 2, generator=g) * 0.1
        t["transformer_blocks.1.attn.to_q.lora_A.weight"] = torch.randn(2, 64, generator=g) * 0.1
        t["transformer_blocks.1.attn.to_q.lora_B.weight"] = torch.randn(64, 2, generator=g) * 0.1
        t["token_refiner.refiner_blocks.0.ff.net.2.lora_A.weight"] = torch.randn(2, 96, generator=g) * 0.1
        t["token_refiner.refiner_blocks.0.ff.net.2.lora_B.weight"] = torch.randn(64, 2, generator=g) * 0.1
    t["proj_out.basis_proj.lora_A.weight"] = torch.randn(2, 64, generator=g) * 0.3
    t["proj_out.basis_proj.lora_B.weight"] = torch.randn(BASES * 32, 2, generator=g) * 0.3
    t["audio_proj_out.basis_proj.lora_A.weight"] = torch.randn(2, 64, generator=g) * 0.3
    t["audio_proj_out.basis_proj.lora_B.weight"] = torch.randn(BASES * 6, 2, generator=g) * 0.3
    t.update(extra or {})
    path = tmp_path / name
    save_file({k: v.contiguous() for k, v in t.items()},
              str(path), metadata={"horizon_steps": steps, "horizon_final_step_scale": scale, "horizon_basis": "triangular"})
    return path


def ctx_for(path):
    return types.SimpleNamespace(model_file=lambda sha: path, memory=types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext()))


def forward(model, hooks=None):
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks = hooks or RunHooks()
    hooks.state.steps = 4
    return model.denoise(cond, shapes, 3, torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]), steppers.STEPPERS["euler"], hooks.stepper(),
                         torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)[0]


def start(tmp_path, model, **settings):
    model.text_encoder = None
    hooks = RunHooks()
    run = ModuleRun("few_step", {"adapter": "x", **settings}, hooks, ctx_for(make_file(tmp_path)), model=model)
    server.sample(run)
    return hooks, run


def test_the_nodes_are_even_with_a_shorter_last_step_and_end_at_clean():
    assert server.nodes(4, 0.5) == pytest.approx([1.0, 1 - 1 / 3.5, 1 - 2 / 3.5, 1 - 3 / 3.5, 0.0])
    assert server.nodes(4, 1.0) == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])
    grid = server.sigmas(server.nodes(4, 0.6), 12.0)
    assert grid[0] == 1.0 and grid[-1] == 0.0 and (grid[:-1] > grid[1:]).all()


@pytest.mark.parametrize("shift", [1.0, 3.0, 12.0])
def test_a_jump_blends_the_copies_as_the_average_over_its_model_time(shift):
    raw_from, raw_to, bases = 0.8, 0.35, 16
    got = head.coefficients(raw_from, raw_to, shift, bases)
    assert got.sum().item() == pytest.approx(1.0, abs=1e-4)               # the hats make up one: a blend never changes the layer's size
    m = torch.linspace(float(head.model_time(raw_from, shift)), float(head.model_time(raw_to, shift)), 20001, dtype=torch.float64)
    progress = 1.0 - head.raw_time(m, shift)
    want = head.hats(progress, bases).mean(dim=0)
    assert torch.allclose(got.double(), want, atol=2e-4)


def test_a_step_with_no_length_takes_the_hats_at_its_point():
    got = head.coefficients(0.4, 0.4, 12.0, 8)
    assert torch.allclose(got, head.hats(0.6, 8).float(), atol=1e-6)
    with pytest.raises(ValueError, match="toward the picture"):
        head.coefficients(0.3, 0.6, 12.0, 8)


def test_the_blended_layer_equals_blending_the_copies_one_by_one():
    layer = torch.nn.Linear(64, 32)
    g = torch.Generator().manual_seed(7)
    down, up = torch.randn(2, 64, generator=g), torch.randn(BASES * 32, 2, generator=g)
    curve = server.Curvature(layer, (down, up), 0.7)
    curve.put(0.9, 0.5, 12.0)
    x = torch.randn(5, 64, generator=g)
    got = curve.hook(layer, (x,), layer(x))
    want = torch.zeros(5, 32)
    for k in range(BASES):
        copy = layer.weight + 0.7 * up.reshape(BASES, 32, 2)[k] @ down
        want += curve.mix[k] * torch.nn.functional.linear(x, copy, layer.bias)
    assert torch.allclose(got, want, atol=1e-5)


def test_the_run_brings_its_own_nodes_shifts_and_euler(tmp_path):
    model = tiny_h3(blocks=2)
    hooks, run = start(tmp_path, model)
    grid = hooks.schedule(torch.linspace(1.0, 0.0, 30))
    assert len(grid) == 5 and grid[0] == 1.0 and grid[-1] == 0
    assert run.values["sampling"].shift == 12.0 and run.values["sampling"].audio_shift == 3.0
    assert run.values["stepper_wrap"](steppers.STEPPERS["dpmpp_2m"]) is steppers.STEPPERS["euler"]
    assert "4 steps" in run.notes[0] and "last step 0.5" in run.notes[0]


def test_the_file_changes_the_answer_and_the_layers_are_left_as_they_were(tmp_path):
    model = tiny_h3(blocks=2)
    before = {k: v.clone() for k, v in model.denoiser.state_dict().items()}
    plain = forward(model)
    hooks, _ = start(tmp_path, model)
    changed = forward(model, hooks)
    assert torch.isfinite(changed).all() and not torch.allclose(changed, plain)
    hooks.close()
    assert torch.equal(forward(model), plain)
    assert all(torch.equal(before[k], v) for k, v in model.denoiser.state_dict().items())


def test_strength_zero_is_the_plain_model(tmp_path):
    model = tiny_h3(blocks=2)
    plain = forward(model)
    hooks, _ = start(tmp_path, model, strength=0.0)
    assert torch.allclose(forward(model, hooks), plain, atol=1e-5)


def test_each_step_blends_the_heads_for_its_own_jump(tmp_path, monkeypatch):
    model = tiny_h3(blocks=2)
    hooks, _ = start(tmp_path, model)
    jumps = []
    real = head.coefficients
    monkeypatch.setattr(head, "coefficients", lambda a, b, shift, bases: (jumps.append((round(a, 4), round(b, 4), shift)), real(a, b, shift, bases))[1])
    forward(model, hooks)
    raw = server.nodes(4, 0.5)
    for i in range(4):
        assert (round(raw[i], 4), round(raw[i + 1], 4), 12.0) in jumps and (round(raw[i], 4), round(raw[i + 1], 4), 3.0) in jumps


def test_a_file_for_other_layers_or_without_a_header_is_refused(tmp_path):
    model = tiny_h3(blocks=2)
    extra = {"transformer_blocks.9.attn.to_out.0.lora_A.weight": torch.zeros(2, 64), "transformer_blocks.9.attn.to_out.0.lora_B.weight": torch.zeros(64, 2)}
    model.text_encoder = None
    run = ModuleRun("few_step", {"adapter": "x"}, RunHooks(), ctx_for(make_file(tmp_path, extra=extra)), model=model)
    with pytest.raises(ValueError, match="does not fit"):
        server.sample(run)
    plain = tmp_path / "plain.safetensors"
    save_file({"a": torch.zeros(1)}, str(plain))
    with pytest.raises(ValueError, match="not an AnyFlow"):
        server.parse(plain)
    with pytest.raises(ValueError, match="no adapter file"):
        server.sample(ModuleRun("few_step", {"adapter": ""}, RunHooks(), ctx_for(None), model=model))
