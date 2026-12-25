import contextlib
import json
import types

import pytest
import torch
from safetensors.torch import save_file

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.few_step.pi_h3 import adapter as ad
from engine.modules.few_step.pi_h3 import server

POLICY = json.dumps({"image": {"type": "DX", "mode": "grid"}, "audio": {"type": "DX", "mode": "grid"}})


def dwd_tensors():
    """A one-layer pixel head for the tiny denoiser (hidden 64, time embedding 40)."""
    from engine.modules.few_step.pi_h3.dwd import SolHead, NormOut
    g = torch.Generator().manual_seed(9)
    out = {}
    norm = NormOut(64, 40, 1e-5)
    head = SolHead(64, (32, 32), 1)
    for prefix, module in (("dwd_norm_out.", norm), ("dwd_pixel_refiner.", head)):
        for k, v in module.state_dict().items():
            val = 1.0 + 0.1 * torch.randn(v.shape, generator=g) if "norm" in k and k.endswith("weight") and v.dim() == 1 else (
                v.clone() if k.endswith("inv_freq") else 0.02 * torch.randn(v.shape, generator=g))
            out[prefix + k] = val.contiguous()
    return out


def make_file(tmp_path, model, name="pi_4step.safetensors", dwd=False, scale_full=1.5, lora=True):
    sd = model.denoiser.state_dict()
    g = torch.Generator().manual_seed(5)
    t = {}
    for i in range(2):
        t[f"transformer_blocks.{i}.attn.to_out.0.weight"] = sd[f"blocks.{i}.attn.out_proj.weight"] * scale_full
        if lora:
            t[f"transformer_blocks.{i}.attn.to_out.0.lora_A.weight"] = torch.randn(2, 64, generator=g) * 0.1
            t[f"transformer_blocks.{i}.attn.to_out.0.lora_B.weight"] = torch.randn(64, 2, generator=g) * 0.1
    t["norm_out.norm.weight"] = sd["final_layer.norm.weight"] * 1.2
    t["proj_out.weight"], t["proj_out.bias"] = sd["final_layer.video_out.weight"] * 0.9, sd["final_layer.video_out.bias"]
    if dwd:
        t.update(dwd_tensors())
    path = tmp_path / name
    save_file({k: v.contiguous() for k, v in t.items()}, str(path), metadata={"policy_config": POLICY})
    return path


def ctx_for(path):
    return types.SimpleNamespace(model_file=lambda sha: path, memory=types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext()))


def forward(model, hooks=None):
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks = hooks or RunHooks()
    hooks.state.steps = 2
    return model.denoise(cond, shapes, 3, torch.tensor([1.0, 0.5, 0.0]), steppers.STEPPERS["euler"], hooks.stepper(),
                         torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)[0]


def start(tmp_path, model, **settings):
    path = make_file(tmp_path, model, **{k: settings.pop(k) for k in ("dwd", "scale_full", "lora", "name") if k in settings})
    hooks = RunHooks()
    run = ModuleRun("pi_h3", {"adapter": "x", **settings}, hooks, ctx_for(path), model=model)
    server.sample(run)
    return hooks, run


def test_the_file_parses_with_native_names_and_a_wrong_model_is_refused(tmp_path):
    model = tiny_h3(blocks=2)
    adapter = ad.parse(make_file(tmp_path, model), "pi_4step.safetensors")
    assert adapter.steps == 4 and "blocks.0.attn.out_proj.weight" in adapter.full and "final_layer.norm.weight" in adapter.full
    assert "blocks.1.attn.out_proj.weight" in adapter.lora
    ad.verify(adapter, model.denoiser)
    with pytest.raises(ValueError, match="does not fit"):
        ad.verify(adapter, tiny_h3(blocks=1).denoiser)


def test_the_run_brings_its_own_shifts_noise_levels_and_euler(tmp_path):
    model = tiny_h3(blocks=2)
    hooks, run = start(tmp_path, model)
    grid = hooks.schedule(torch.linspace(1.0, 0.0, 30))
    assert len(grid) == 5 and grid[-1] == 0 and (grid[:-1] > grid[1:]).all()
    assert run.values["sampling"].shift == 12.0 and run.values["sampling"].audio_shift == 3.0
    assert run.values["stepper_wrap"](steppers.STEPPERS["dpmpp_2m"]) is steppers.STEPPERS["euler"]
    assert hooks.state is not None


def test_the_file_changes_the_answer_and_the_layers_are_left_as_they_were(tmp_path):
    model = tiny_h3(blocks=2)
    before = {k: v.clone() for k, v in model.denoiser.state_dict().items()}
    plain = forward(model)
    hooks, run = start(tmp_path, model)
    changed = forward(model, hooks)
    assert torch.isfinite(changed).all() and not torch.allclose(changed, plain)
    hooks.close()
    assert torch.equal(forward(model), plain)
    assert all(torch.equal(before[k], v) for k, v in model.denoiser.state_dict().items())


def test_strength_zero_is_the_plain_model_and_full_tensors_alone_do_move_it(tmp_path):
    model = tiny_h3(blocks=2)
    plain = forward(model)
    hooks, _ = start(tmp_path, model, strength=0.0)
    assert torch.allclose(forward(model, hooks), plain, atol=1e-6)
    hooks.close()
    hooks, _ = start(tmp_path, model, lora=False)
    assert not torch.allclose(forward(model, hooks), plain)


def test_a_dwd_file_makes_the_pictures_from_the_last_step_and_leaves_the_video_decode_out(tmp_path):
    model = tiny_h3(blocks=2)
    hooks, _ = start(tmp_path, model, dwd=True)
    assert hooks.state.dwd and hooks.state.pixels is None
    forward(model, hooks)
    pixels = hooks.state.pixels
    assert pixels is not None and pixels.shape == (9, 96, 96, 3)           # 3 latent frames: 3 + 2 * 4 frames, 16 px a latent cell
    assert torch.isfinite(pixels).all() and pixels.min() >= 0 and pixels.max() <= 1
    assert all(not p.requires_grad for p in model.denoiser.parameters())
    hooks.close()


def test_a_run_that_stops_before_the_last_step_leaves_no_pixels(tmp_path):
    model = tiny_h3(blocks=2)
    hooks, _ = start(tmp_path, model, dwd=True)
    hooks.state.probing = True
    forward(model, hooks)
    assert hooks.state.pixels is None


def test_a_file_that_is_not_pi_h3_or_has_no_step_count_is_refused(tmp_path):
    model = tiny_h3(blocks=2)
    with pytest.raises(ValueError, match="cannot be told"):
        start(tmp_path, model, name="adapter.safetensors")
    hooks, run = start(tmp_path, model, name="adapter.safetensors", steps="2")
    assert len(hooks.schedule(torch.linspace(1, 0, 9))) == 3


def test_denoise_uses_the_shifts_a_module_brings():
    import copy
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    other = copy.copy(model.sampling)
    other.shift = 3.0

    def go(**kw):
        hooks = RunHooks()
        hooks.state.steps = 2
        return model.denoise(cond, shapes, 3, torch.tensor([1.0, 0.5, 0.0]), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                             wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, **kw)[0]
    assert torch.equal(go(), go(sampling=model.sampling)) and not torch.allclose(go(), go(sampling=other))


def test_the_file_replaces_weights_of_an_int8_model_too(tmp_path):
    from backend import quant
    plain, packed = tiny_h3(blocks=2), tiny_h3(blocks=2)
    packed.denoiser.load_state_dict(plain.denoiser.state_dict())
    names = [n for n, m in packed.denoiser.named_modules() if n.endswith("attn.out_proj") and n.startswith("blocks.")]
    quant.to_int8_rot(packed.denoiser, names, 16)
    path = make_file(tmp_path, plain)
    outs = []
    for model in (plain, packed):
        hooks = RunHooks()
        server.sample(ModuleRun("pi_h3", {"adapter": "x"}, hooks, ctx_for(path), model=model))
        outs.append(forward(model, hooks))
        hooks.close()
    assert type(packed.denoiser.get_submodule(names[0])).__name__ != "Linear"
    assert torch.allclose(outs[0], outs[1], atol=1e-5)          # the replaced layers are the file's in both


def test_a_bias_alone_is_replaced_in_any_layer():
    layer = torch.nn.Linear(4, 3)
    r = server.Replace(layer)
    r.tensors["bias"] = torch.ones(3)
    x = torch.randn(2, 4)
    assert torch.allclose(r.hook(layer, (x,), layer(x)), x @ layer.weight.T + 1, atol=1e-6)


@pytest.mark.parametrize("merge", [False, True])
def test_an_ordinary_lora_still_acts_on_a_layer_the_file_replaces(tmp_path, merge):
    from backend.hooks import Addition
    model = tiny_h3(blocks=2)
    layer = model.denoiser.blocks[0].attn.out_proj
    made = lambda: Addition(down=torch.randn(2, layer.in_features, generator=torch.Generator().manual_seed(3)),        # noqa: E731
                            up=torch.randn(layer.out_features, 2, generator=torch.Generator().manual_seed(4)), scale=1.0)
    path = make_file(tmp_path, model, lora=False)
    x = torch.randn(3, layer.in_features)
    answers = []
    for with_lora in (False, True):
        hooks = RunHooks()
        if with_lora and merge:
            hooks.merges[layer], hooks.merge_key = [made()], [("sha", 1.0, "denoiser")]
        elif with_lora:
            hooks.additions.add(layer, made())
        server.sample(ModuleRun("pi_h3", {"adapter": "x"}, hooks, ctx_for(path), model=model))
        assert layer not in hooks.merges and (not merge or not with_lora or len(hooks.merge_key) == 2)
        answers.append(layer(x))
        hooks.close()
    one = made()
    assert torch.allclose(answers[1] - answers[0], x @ one.down.T @ one.up.T, atol=1e-4)
