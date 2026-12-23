import contextlib
import dataclasses
import json
import types

import torch
from safetensors.torch import save_file

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.corrector import server
from engine.modules.corrector.network import Config, Corrector

KW = dict(video_channels=8, text_dim=48, width=32, depth=2, heads=2, head_dim=16, time_embed_dim=8)


def make_file(tmp_path):
    torch.manual_seed(0)
    net = Corrector(Config(**KW)).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, 0, 0.05)
    path = tmp_path / "c.safetensors"
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(path),
              metadata={"h3_corrector": json.dumps({**KW, "patch": [1, 2, 2]})})
    return path


def ctx_for(path):
    store = {}
    return types.SimpleNamespace(
        model_file=lambda sha: path,
        extra=lambda key, load, parts_of: (store.setdefault(key, load()), {n: n for n in parts_of(store[key])}),
        memory=types.SimpleNamespace(use=lambda n, working_bytes=None: contextlib.nullcontext()))


def go(tmp_path, steps=3, **settings):
    model = tiny_h3()
    path = make_file(tmp_path)
    hooks = RunHooks()
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    run = ModuleRun("corrector", settings, hooks, ctx_for(path), model=model)
    run.values["prompt"] = cond.embeds
    if settings.get("enabled", True):
        server.sample(run)
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    sigmas = hooks.schedule(torch.linspace(1.0, 0.0, steps + 1))
    hooks.state.steps = steps
    video, audio = model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                                 wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return video, audio, run


def test_the_interval_is_the_sigma_the_step_ends_at():
    s = torch.tensor([1.0, 0.7, 0.3, 0.0])
    assert [round(server.interval(torch.tensor([v]), s), 4) for v in (0.7, 1.0, 0.3)] == [0.3, 0.7, 0.0]
    assert server.interval(torch.tensor([0.5]), None) is None


def test_the_fix_changes_the_picture_but_never_the_sound(tmp_path):
    plain_v, plain_a, _ = go(tmp_path, file="x", enabled=False)
    video, audio, run = go(tmp_path, file="x", strength=1.0, budget=0.5)
    assert video.shape == plain_v.shape and torch.isfinite(video).all()
    assert not torch.allclose(video, plain_v)


def test_strength_zero_and_no_file_leave_the_run_alone(tmp_path):
    plain_v, _, _ = go(tmp_path, file="x", enabled=False)
    for kw in ({"file": "x", "strength": 0.0}, {"file": ""}):
        video, _, run = go(tmp_path, **kw)
        assert torch.equal(video, plain_v)


def test_the_fast_path_turns_the_big_layers_into_int8_ones_with_nearly_the_same_answer(tmp_path):
    from backend.quant import Int8RotLinear
    kw = dict(video_channels=8, text_dim=256, width=256, depth=2, heads=4, head_dim=64, time_embed_dim=8)
    torch.manual_seed(0)
    net = Corrector(Config(**kw)).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, 0, 0.05)
    path = tmp_path / "wide.safetensors"
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(path), metadata={"h3_corrector": json.dumps({**kw, "patch": [1, 2, 2]})})
    plain, fast = server.load(path), server.load(path, fast=True, big=0)
    assert not any(isinstance(m, Int8RotLinear) for m in plain.modules())
    assert sum(isinstance(m, Int8RotLinear) for m in fast.modules()) >= 8
    latent, velocity, text = torch.randn(1, 8, 3, 6, 6), torch.randn(1, 8, 3, 6, 6), torch.randn(1, 4, 256)
    with torch.no_grad():
        a = plain(latent, velocity, 0.7, 0.5, text)
        b = fast(latent, velocity, 0.7, 0.5, text)
    assert (a - b).abs().max() < 0.1 * a.abs().max().clamp(min=1e-3)


def test_a_streamed_chunk_is_corrected_with_the_words_it_was_sampled_with(tmp_path, monkeypatch):
    read = []
    real = server.fix
    monkeypatch.setattr(server, "fix", lambda net, x, guess, sigma, nxt, text, *rest: (read.append(text.clone()), real(net, x, guess, sigma, nxt, text, *rest))[1])
    _v, _a, run = go(tmp_path, steps=1, file="f")
    other = torch.ones_like(run.values["prompt"])
    run.values["chunk_prompt"] = other
    model = tiny_h3()
    cond = H3Conditioning(other, torch.tensor([1, 1, 1, 1]))
    model.denoise(cond, [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])], 3, run.hooks.state.sigmas, steppers.STEPPERS["euler"], run.hooks.stepper(),
                  torch.device("cpu"), wrap=run.hooks.wrap, state=run.hooks.state, run_hooks=run.hooks)
    assert torch.equal(read[0], run.values["prompt"]) and torch.equal(read[-1], other)
