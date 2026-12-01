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
from engine.modules.ptd import adapters, schedule, server

RANK = 2


def epfl_file(tmp_path, model, hops=4, seed=0, bad_head=False):
    """A synthetic EPFL-style file: rank-2 experts for every layer of every hop, plus the two heads."""
    g = torch.Generator().manual_seed(seed)
    net = model.denoiser
    t = {}

    def pair(module, out_f, in_f):
        for h in range(hops):
            t[f"transformer.{module}.lora_A.{h}.weight"] = torch.randn(RANK, in_f, generator=g) * 0.2
            t[f"transformer.{module}.lora_B.{h}.weight"] = torch.randn(out_f, RANK, generator=g) * 0.2
    for kind, count, prefix in (("transformer_blocks", len(net.blocks), "blocks"), ("token_refiner.refiner_blocks", len(net.token_refiner.blocks), "token_refiner.blocks")):
        for i in range(count):
            q = net.get_submodule(f"{prefix}.{i}.attn.qkv_proj")
            for part in ("to_q", "to_k", "to_v"):
                pair(f"{kind}.{i}.attn.{part}", q.out_features // 3, q.in_features)
            o, f1, f2 = (net.get_submodule(f"{prefix}.{i}.{n}") for n in ("attn.out_proj", "mlp.fc1", "mlp.fc2"))
            pair(f"{kind}.{i}.attn.to_out.0", o.out_features, o.in_features)
            pair(f"{kind}.{i}.ff.net.0.proj", f1.out_features, f1.in_features)
            pair(f"{kind}.{i}.ff.net.2", f2.out_features, f2.in_features)
    pair("proj_out.main", net.final_layer.video_out.out_features, net.final_layer.video_out.in_features)
    pair("audio_proj_out.main", net.final_layer.audio_out.out_features, net.final_layer.audio_out.in_features)
    path = tmp_path / "ptd.safetensors"
    save_file({k: v.contiguous() for k, v in t.items()}, str(path), metadata={"ptd_recipe": "h3_4step"})
    return path


def ctx_for(path):
    return types.SimpleNamespace(model_file=lambda sha: path, memory=types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext()))


def forward(model, hooks, values=None, steps=4):
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    values = values or {}
    sigmas = hooks.schedule(torch.linspace(1.0, 0.0, steps + 1))
    hooks.state.steps = len(sigmas) - 1
    video, audio = model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                                 state=hooks.state, run_hooks=hooks, stepper_wrap=values.get("stepper_wrap"), sampling=values.get("sampling"))
    return video, audio


def test_the_recipe_parses_into_a_bank_that_fits_the_model(tmp_path):
    model = tiny_h3(blocks=2)
    adapter = adapters.parse(epfl_file(tmp_path, model), "ptd.safetensors")
    assert adapter.hops == 4 and adapter.grid == schedule.RECIPES["h3_4step"] and not adapter.heads and not adapter.int8
    adapters.verify(adapter, model.denoiser)
    with pytest.raises(ValueError, match="does not match"):
        adapters.verify(adapter, tiny_h3(blocks=3).denoiser)


def test_a_run_walks_the_files_hop_times_and_the_experts_move_the_answer(tmp_path):
    model = tiny_h3(blocks=2)
    before = {k: v.clone() for k, v in model.denoiser.state_dict().items()}
    plain = forward(model, RunHooks())
    hooks = RunHooks()
    run = ModuleRun("ptd", {"adapter": "x"}, hooks, ctx_for(epfl_file(tmp_path, model)), model=model)
    server.sample(run)
    seen = []
    hooks.add("model_call", lambda call, x, sigma, *r: (seen.append((hooks.state.step, round(float(sigma.flatten()[0]), 3))), call(x, sigma, *r))[1])
    video, audio = forward(model, hooks, run.values)
    assert [h for _, h in seen] == [0.999, 0.947, 0.857, 0.667] and [i for i, _ in seen] == [0, 1, 2, 3]
    assert torch.isfinite(video).all() and not torch.allclose(video, plain[0]) and not torch.allclose(audio, plain[1])
    hooks.close()
    assert torch.equal(forward(model, RunHooks())[0], plain[0])
    assert all(torch.equal(before[k], v) for k, v in model.denoiser.state_dict().items())


def test_each_hop_has_its_own_experts(tmp_path):
    model = tiny_h3(blocks=2)
    hooks = RunHooks()
    run = ModuleRun("ptd", {"adapter": "x"}, hooks, ctx_for(epfl_file(tmp_path, model)), model=model)
    server.sample(run)
    x = torch.randn(1, 5, 64)
    layer = model.denoiser.blocks[0].attn.out_proj
    seen = []
    hooks.add("model_call", lambda call, xx, sigma, *r: (seen.append(layer(x)), call(xx, sigma, *r))[1])      # inside the PTD hook: the hop is already set
    forward(model, hooks, run.values)
    assert len(seen) == 4 and all(not torch.allclose(seen[0], o) for o in seen[1:]) and not torch.allclose(seen[1], seen[2])


def test_the_sound_and_picture_shifts_follow_the_shared_clock(tmp_path):
    model = tiny_h3(blocks=2)
    hooks = RunHooks()
    run = ModuleRun("ptd", {"adapter": "x"}, hooks, ctx_for(epfl_file(tmp_path, model)), model=model)
    server.sample(run)
    own = run.values["sampling"]
    forward(model, hooks, run.values)
    assert own.shift == 1.0 and own.audio_scale == 1.0
    assert own.audio_shift == pytest.approx(schedule.native_audio_shift(0.667))        # the last hop's


def test_a_second_pass_is_refused_and_a_missing_file_is_asked_for(tmp_path):
    model = tiny_h3(blocks=2)
    hooks = RunHooks()
    run = ModuleRun("ptd", {"adapter": "x"}, hooks, ctx_for(epfl_file(tmp_path, model)), model=model)
    server.sample(run)
    hooks.state.later_pass = True
    with pytest.raises(ValueError, match="one pass"):
        forward(model, hooks, run.values)
    with pytest.raises(ValueError, match="no adapter"):
        server.sample(ModuleRun("ptd", {"adapter": ""}, RunHooks(), ctx_for(None), model=model))


def ref2va_file(tmp_path, model, hops=4, steps=32):
    g = torch.Generator().manual_seed(4)
    net = model.denoiser
    t = {}

    def stack(module, out_f, in_f):
        t[f"{module}.lora_down"] = torch.randn(hops, RANK, in_f, generator=g) * 0.2
        t[f"{module}.lora_up"] = torch.randn(hops, out_f, RANK, generator=g) * 0.2
    for kind, count, prefix in (("transformer_blocks", len(net.blocks), "blocks"), ("token_refiner.refiner_blocks", len(net.token_refiner.blocks), "token_refiner.blocks")):
        for i in range(count):
            q = net.get_submodule(f"{prefix}.{i}.attn.qkv_proj")
            for part in ("to_q", "to_k", "to_v"):
                stack(f"{kind}.{i}.attn.{part}", q.out_features // 3, q.in_features)
            for n, d in (("attn.to_out.0", "attn.out_proj"), ("ff.net.0.proj", "mlp.fc1"), ("ff.net.2", "mlp.fc2")):
                m = net.get_submodule(f"{prefix}.{i}.{d}")
                stack(f"{kind}.{i}.{n}", m.out_features, m.in_features)
    for key, head in (("proj_out", net.final_layer.video_out), ("audio_proj_out", net.final_layer.audio_out)):
        t[f"{key}.weight"] = torch.randn(steps, head.out_features, head.in_features, generator=g) * 0.1
        t[f"{key}.bias"] = torch.randn(steps, head.out_features, generator=g) * 0.1
    path = tmp_path / "ref2va.safetensors"
    save_file({k: v.contiguous() for k, v in t.items()}, str(path), metadata={"ptd_num_hops": str(hops), "pdd_num_steps": str(steps), "lora_rank": str(RANK), "lora_alpha": str(RANK)})
    return path


def test_a_ref2va_file_brings_fused_heads_per_hop(tmp_path):
    model = tiny_h3(blocks=2)
    adapter = adapters.parse(ref2va_file(tmp_path, model), "ref2va.safetensors")
    assert adapter.hops == 4 and len(adapter.heads) == 4 and len(adapter.grid) == 5
    adapters.verify(adapter, model.denoiser)
    plain = forward(model, RunHooks())
    hooks = RunHooks()
    run = ModuleRun("ptd", {"adapter": "x"}, hooks, ctx_for(ref2va_file(tmp_path, model)), model=model)
    server.sample(run)
    video, audio = forward(model, hooks, run.values)
    assert torch.isfinite(video).all() and not torch.allclose(video, plain[0])
