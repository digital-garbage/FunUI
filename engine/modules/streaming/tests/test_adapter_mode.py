"""The SparkStreamer adapter on a tiny H3: read from a real .pt archive, laid on the model, four consistency steps."""

import types

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3.spark import adapter as A
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.streaming import server

RANK = 4


def tiny_adapter(model, path, seed=0):
    g = torch.Generator().manual_seed(seed)
    net = model.denoiser
    st = {}

    def pair(prefix, i, o, ctx):
        sfx = ".context" if ctx else ""
        st[f"base_model.model.{prefix}.lora_A{sfx}.weight"] = torch.randn(RANK, i, generator=g) * 0.05
        st[f"base_model.model.{prefix}.lora_B{sfx}.weight"] = torch.randn(o, RANK, generator=g) * 0.05

    for ctx in (False, True):
        for stem, count in (("transformer_blocks", len(net.blocks)), ("token_refiner.refiner_blocks", len(net.token_refiner.blocks))):
            for i in range(count):
                blk = net.blocks[i] if stem == "transformer_blocks" else net.token_refiner.blocks[i]
                hidden, inner = blk.attn.qkv_proj.in_features, blk.attn.out_proj.in_features
                for n in ("to_q", "to_k", "to_v"):
                    pair(f"{stem}.{i}.attn.{n}", hidden, inner, ctx)
                pair(f"{stem}.{i}.attn.to_out.0", inner, hidden, ctx)
                pair(f"{stem}.{i}.ff.net.0.proj", hidden, blk.mlp.fc1.out_features, ctx)
                pair(f"{stem}.{i}.ff.net.2", blk.mlp.fc2.in_features, hidden, ctx)
        for i, blk in enumerate(net.blocks):
            d, h = blk.attn.head_dim, blk.attn.heads
            which = "rola_context" if ctx else "rola"
            for name, shape in (("proj_q.weight", (d, d)), ("proj_k.weight", (d, d)), ("gate_proj.weight", (1, d)), ("gate_bias", (h,))):
                st[f"base_model.model.transformer_blocks.{i}.attn.{which}.{name}"] = torch.randn(*shape, generator=g) * 0.3
    meta = {"schema": A.SCHEMA, "rank": RANK, "alpha": RANK, "rola": {"config": {"block_size": 64, "dense_chunks": 2, "topk_ratio": 0.1}}}
    torch.save({"metadata": meta, "state": st}, path)
    return path


def ctx_for(path):
    return types.SimpleNamespace(model_file=lambda sha: path)


def chunk(model, hooks, values, keyframes=None):
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 5, 6, 6]), torch.Size([1, 6, 2, 28])]
    base = torch.linspace(1.0, 0.0, 6)
    sigmas = hooks.schedule(base)
    hooks.state.steps = len(sigmas) - 1
    wrap = values.get("stepper_wrap") or (lambda fn: fn)
    return model.denoise(cond, shapes, 3, sigmas, wrap(steppers.STEPPERS["euler"]), hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                         state=hooks.state, run_hooks=hooks, keyframes=keyframes, stepper_wrap=values.get("stepper_wrap"))


def test_the_adapter_loads_from_a_torch_archive_and_changes_the_run_until_the_hooks_go(tmp_path):
    model = tiny_h3(blocks=2)
    path = tiny_adapter(model, tmp_path / "adapter.pt")
    hooks = RunHooks()
    run = ModuleRun("streaming", {"enabled": True, "mode": "spark", "adapter": "x", "history": 2}, hooks, ctx_for(path), model=model)
    plain = chunk(model, RunHooks(), {})
    server.sample(run)
    assert run.values["streaming"]["history"] == 5, "the adapter was trained to see five finished chunks"
    assert any("RoLA on 2 blocks" in n for n in run.notes)
    calls = []
    hooks.add("model_call", lambda call, x, sigma, *r: (calls.append(round(float(sigma.flatten()[0]), 3)), call(x, sigma, *r))[1])
    video, audio = chunk(model, hooks, run.values)
    assert len(calls) == 4 and calls[1:] == [0.973, 0.923, 0.8] and torch.isfinite(video).all() and torch.isfinite(audio).all()
    assert not torch.allclose(video, plain[0])
    hooks.close()
    assert torch.equal(chunk(model, RunHooks(), {})[0], plain[0]), "weights were never touched, and the hooks are gone"


def test_a_finished_chunk_in_view_is_read_by_the_context_set(tmp_path):
    model = tiny_h3(blocks=2)
    path = tiny_adapter(model, tmp_path / "adapter.pt")
    hooks = RunHooks()
    run = ModuleRun("streaming", {"enabled": True, "mode": "spark", "adapter": "x"}, hooks, ctx_for(path), model=model)
    server.sample(run)
    v0, a0 = chunk(model, hooks, run.values)
    past = {"index": -17, "latent": v0, "audio_latent": a0}
    with_past = chunk(model, hooks, run.values, [past])[0]
    assert torch.isfinite(with_past).all() and not torch.allclose(with_past, v0)


def test_without_an_adapter_the_module_only_asks_for_chunks(tmp_path):
    model = tiny_h3(blocks=2)
    run = ModuleRun("streaming", {"enabled": True, "motion_continuity": False, "history": 3, "every": 2}, RunHooks(), ctx_for(None), model=model)
    server.sample(run)
    assert run.values["streaming"] == {"timed": [], "motion_continuity": False, "history": 3, "anchor": True, "every": 2, "camera": None, "cache": None, "continue_wording": False, "mix": None, "chunk": 5, "seam": "alone", "refs_each": True, "sound": "tail", "past_first": False, "tail": 0} and "stepper_wrap" not in run.values
    with pytest.raises(ValueError, match="1 to 5"):
        server.sample(ModuleRun("streaming", {"motion_continuity": False, "history": 9}, RunHooks(), ctx_for(None), model=model))


def test_plain_chunks_continue_the_motion_unless_it_is_switched_off():
    from engine.modules import streaming
    from shared.settings import defaults
    for settings in ({"enabled": True}, {**defaults(streaming.SETTINGS), "enabled": True}):
        run = ModuleRun("streaming", settings, RunHooks(), ctx_for(None), model=tiny_h3(blocks=2))
        server.sample(run)
        assert run.values["streaming"]["motion_continuity"] is True and run.values["streaming"]["history"] == 0


def test_the_grid_is_the_adapters_own_four_levels():
    assert [round(float(s), 3) for s in server.grid()] == [1.0, 0.973, 0.923, 0.8, 0.0]


def test_a_camera_move_changes_the_chunk_and_static_does_not(tmp_path):
    model = tiny_h3(blocks=2)
    path = tiny_adapter(model, tmp_path / "adapter.pt")
    outs = {}
    for move in ("static", "pan"):
        hooks = RunHooks()
        run = ModuleRun("streaming", {"enabled": True, "mode": "spark", "adapter": "x", "camera": move, "camera_amount": 2.0}, hooks, ctx_for(path), model=model)
        server.sample(run)
        assert (run.values["streaming"]["camera"] is None) == (move == "static")
        if move == "pan":
            run.values["streaming"]["camera"].origin = 17
        outs[move] = chunk(model, hooks, run.values)[0]
        assert torch.isfinite(outs[move]).all()
        hooks.close()
    assert not torch.allclose(outs["static"], outs["pan"])


def test_settings_of_another_mode_are_not_used():
    run = ModuleRun("streaming", {"enabled": True, "camera": "orbit", "adapter": "x"}, RunHooks(), ctx_for(None), model=tiny_h3(blocks=2))
    server.sample(run)
    assert run.values["streaming"]["camera"] is None and "stepper_wrap" not in run.values, "plain mode: the adapter and its camera are left out"
    notes = []                                               # a mode with no file is not a failure: the run goes on in plain mode, with a note
    spark = ModuleRun("streaming", {"enabled": True, "mode": "spark"}, RunHooks(), ctx_for(None), model=tiny_h3(blocks=2))
    spark.note = notes.append
    server.sample(spark)
    assert any("needs its adapter file" in n and "plain mode" in n for n in notes)


def test_steps_per_chunk_without_the_adapter_thin_the_schedule_and_zero_keeps_it():
    base = torch.linspace(1.0, 0.0, 25)
    for want, expect in ((8, 8), (0, 24), (40, 24)):
        hooks = RunHooks()
        run = ModuleRun("streaming", {"enabled": True, "steps": want}, hooks, ctx_for(None), model=tiny_h3(blocks=2))
        server.sample(run)
        got = hooks.schedule(base)
        assert len(got) - 1 == expect and float(got[0]) == 1.0 and float(got[-1]) == 0.0


def test_the_cache_with_the_adapter_commits_then_steps_on_the_new_chunk_only(tmp_path):
    model = tiny_h3(blocks=2)
    path = tiny_adapter(model, tmp_path / "adapter.pt")
    hooks = RunHooks()
    run = ModuleRun("streaming", {"enabled": True, "mode": "spark", "adapter": "x"}, hooks, ctx_for(path), model=model)
    server.sample(run)
    cache = run.values["streaming"]["cache"]
    assert cache is not None, "auto means on with the adapter"
    v0, a0 = chunk(model, hooks, run.values)
    cache.capturing = True
    chunk(model, hooks, run.values, [{"index": -17, "latent": v0, "audio_latent": a0}])
    cache.capturing = False
    assert cache.blocks and cache.bytes() > 0
    cache.live = True
    video, audio = chunk(model, hooks, run.values)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    plain = ModuleRun("streaming", {"enabled": True, "mode": "plain", "motion_continuity": False, "cache": "on"}, RunHooks(), ctx_for(path), model=model)
    server.sample(plain)
    assert plain.values["streaming"]["cache"] is not None, "plain mode keeps its own cache switch"


def test_the_camera_follows_the_chunk_length():
    from engine.models.h3.spark import camera
    assert [camera.latent_pixel_frame(k) for k in range(7)] == [0, 4, 8, 12, 16, 17, 21]
    assert [camera.latent_pixel_frame(k, 3) for k in range(7)] == [0, 4, 8, 9, 13, 17, 18]


@pytest.mark.parametrize("older", [False, True])
def test_motion_disables_cache_even_with_saved_classic_settings(older):
    settings = {"mode": "plain", "motion_continuity": True, "cache": "on",
                "older_history": older, "older_count": 2, "history": 4}
    run = ModuleRun("streaming", settings, RunHooks(), ctx_for(None), model=tiny_h3(blocks=2))
    server.sample(run)
    cfg = run.values["streaming"]
    assert cfg["cache"] is None and "history_cache" not in run.values
    assert cfg["older_count"] == (2 if older else 0)


@pytest.mark.parametrize("rows", [128, 100])
def test_weighted_words_count_in_the_block_sparse_part(rows):
    from engine.models.h3.spark import rola
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, rows, 8, generator=g) for _ in range(3))
    fixed_k, fixed_v = (torch.randn(2, 4, 8, generator=g) for _ in range(2))
    bias = torch.tensor([0., 2., 0., 0.])
    got = rola.sparse_rows(q, k, v, fixed_k, fixed_v, 1, ratio=1.0, fixed_bias=bias)
    want = torch.nn.functional.scaled_dot_product_attention(
        q[:, 64:], torch.cat([fixed_k, k], dim=1), torch.cat([fixed_v, v], dim=1), attn_mask=torch.nn.functional.pad(bias, (0, rows))[None])
    assert torch.allclose(got, want, atol=1e-5)


def test_the_adapter_refuses_to_run_with_few_step_sampling(tmp_path):
    model = tiny_h3(blocks=2)
    path = tiny_adapter(model, tmp_path / "adapter.pt")
    run = ModuleRun("streaming", {"enabled": True, "mode": "spark", "adapter": "x"}, RunHooks(), ctx_for(path), model=model, values={"few_step": True})
    with pytest.raises(ValueError, match="Turn one of them off"):
        server.sample(run)
