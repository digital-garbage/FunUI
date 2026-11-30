"""Two stages on ComfyUI's real MiniMaxH3 class (a few thousand parameters, CPU), through ComfyUI's own guider:
the wrapper sits on the model, so no FunUI sampler is needed."""

import pytest
import torch


@pytest.fixture(scope="module")
def model(comfyui):
    import comfy.model_patcher as mp
    import comfy.supported_models as sm
    torch.manual_seed(0)
    config = sm.MiniMaxH3(dict(
        image_model="minimax_h3", hidden_size=64, num_layers=4, token_refiner_num_layers=1, num_attention_heads=2,
        attention_head_dim=32, ffn_hidden_size=64, text_dim=48, timestep_input_dim=32, time_embed_hidden_size=64,
        time_embed_dim=32, rope_inv_freq_len=4))
    config.set_inference_dtype(torch.float32, None)
    base = config.get_model({}, device=torch.device("cpu"))
    for p in base.diffusion_model.parameters():
        torch.nn.init.normal_(p, std=0.05)
        p.requires_grad_(False)
    return mp.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def _run(model, values, sigmas=(1.0, 0.9, 0.7, 0.3, 0.0), latent=None, seen=None, mask=None):
    import comfy.samplers
    from comfy.nested_tensor import NestedTensor
    from modules.sampling.two_stage import install
    patched = model.clone()
    note = install(patched, values, "funui.two_stage")
    calls = []
    hook = patched.model.diffusion_model.register_forward_pre_hook(
        lambda m, a: calls.append(tuple(a[0][0].shape[-2:]) if isinstance(a[0], (list, tuple)) else tuple(a[0].shape[-2:])))
    if seen is not None:
        patched.model.diffusion_model.register_forward_pre_hook(
            lambda m, a, kw: seen.append(kw["transformer_options"]["sample_sigmas"].tolist()), with_kwargs=True)
    guider = comfy.samplers.CFGGuider(patched)
    cond = [[torch.randn(1, 5, 48), {}]]
    guider.set_conds(cond, cond)
    guider.set_cfg(1.0)
    latent = latent or NestedTensor((torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 3)))
    noise = NestedTensor((torch.randn(1, 24, 2, 8, 8), torch.randn(1, 32, 2, 3)))
    try:
        out = guider.sample(noise, latent, comfy.samplers.sampler_object("euler"), torch.tensor(sigmas),
                            denoise_mask=mask, seed=1, disable_pbar=True)
    finally:
        hook.remove()
    return note, out, calls


def test_first_steps_run_small_and_the_rest_full_size(model):
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2})
    assert "first 2 step(s)" in note
    assert calls == [(4, 4), (4, 4), (8, 8), (8, 8)]       # 2 steps at half the latent, then 2 at full
    video, audio = out.unbind()
    assert video.shape == (1, 24, 2, 8, 8) and audio.shape == (1, 32, 2, 3)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()


def test_the_first_stage_can_run_the_whole_schedule_and_the_full_size_only_redoes_the_end(model):
    seen = []
    sigmas = (1.0, 0.9, 0.7, 0.3, 0.0)
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 4, "finish_first": True, "refine_steps": 2, "back_up": 0.0}, sigmas=sigmas, seen=seen)
    assert "whole schedule" in note and "2 at the full" in note
    assert calls == [(4, 4)] * 4 + [(8, 8)] * 2                # four steps small (the finished video), the last two at full size
    assert seen[0] == pytest.approx(list(sigmas)) and seen[3] == pytest.approx(list(sigmas))
    assert seen[4] == pytest.approx([0.7, 0.3, 0.0])            # the refine pass sees its own short schedule


def test_the_two_step_counts_add_up_to_the_calls_and_the_first_stage_covers_the_whole_range(model):
    seen = []
    sigmas = (1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0.0)          # a run of 7 steps: set 4 + 3
    _note, _out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 4, "finish_first": True, "refine_steps": 3, "back_up": 0.0}, sigmas=sigmas, seen=seen)
    assert calls == [(4, 4)] * 4 + [(8, 8)] * 3
    assert len(seen[0]) == 5 and seen[0][0] == 1.0 and seen[0][-1] == 0.0       # stage one: its own 4 steps, 1 down to 0
    assert seen[4] == pytest.approx([0.5, 0.3, 0.1, 0.0])                         # stage two: the last 3 steps of the run's schedule


def test_with_both_step_counts_set_the_samplers_own_steps_are_not_used(model):
    sigmas = (1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0.0)          # the sampler says 7
    note, _out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 3, "refine_steps": 2, "back_up": 0.0}, sigmas=sigmas)
    assert calls == [(4, 4)] * 3 + [(8, 8)] * 2                # 3 + 2 calls, not 7
    _note, _out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 6, "refine_steps": 5, "back_up": 0.0}, sigmas=sigmas)
    assert calls == [(4, 4)] * 6 + [(8, 8)] * 5                # more than the run's steps works too


def test_off_means_the_plain_run(model):
    note, out, calls = _run(model, {"enabled": False})
    assert note is None and calls == [(8, 8)] * 4


def test_a_run_that_cannot_be_cut_is_left_alone(model):
    from comfy.nested_tensor import NestedTensor
    started = NestedTensor((torch.ones(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 3)))
    _n, _o, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2}, latent=started)
    assert calls == [(8, 8)] * 4                             # a start from a picture is not cut
    _n, _o, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 4})
    assert calls == [(8, 8)] * 4                             # nothing would be left for the full size


def test_a_model_that_holds_its_start_picture_in_the_latent_is_cut_with_the_picture_and_its_mask_shrunk(model, monkeypatch):
    from comfy.nested_tensor import NestedTensor
    from modules.sampling.two_stage import stages
    monkeypatch.setattr(stages, "takes_picture", lambda guider: True)           # what an LTX model says
    video = torch.zeros(1, 24, 2, 8, 8)
    video[:, :, 0] = 1.0                                                          # frame 0 is the picture
    mask = torch.ones(1, 1, 2, 8, 8)
    mask[:, :, 0] = 0.0                                                           # and it is kept
    started = NestedTensor((video, torch.zeros(1, 32, 2, 3)))
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2}, latent=started, mask=mask)
    assert "first 2 step(s)" in note and calls == [(4, 4), (4, 4), (8, 8), (8, 8)]
    picture = out.unbind()[0][:, :, 0]
    assert torch.allclose(picture, torch.ones_like(picture), atol=1e-4)           # the picture's own frame came back at full size, untouched


def test_every_stage_sees_the_whole_schedule(model):
    seen = []
    sigmas = (1.0, 0.9, 0.7, 0.3, 0.0)
    _run(model, {"enabled": True, "size": 0.5, "steps": 2, "back_up": 0.0}, sigmas=sigmas, seen=seen)
    assert len(seen) == 4 and all(s == pytest.approx(list(sigmas)) for s in seen)


def test_backing_up_still_lets_every_call_find_its_step(model):
    """Step windows find the step by its sigma in the schedule the model sees: the backed-up start must be in it."""
    from core import dit_hooks
    found = []
    import comfy.samplers
    seen = []
    _run(model, {"enabled": True, "size": 0.5, "steps": 2, "back_up": 0.5}, sigmas=(1.0, 0.9, 0.7, 0.3, 0.0), seen=seen)
    assert len(seen) == 4 and all(len(s) == 5 and abs(s[2] - 0.8) < 1e-3 for s in seen)
    for i, sig in enumerate([1.0, 0.9, 0.8, 0.3]):
        where = dit_hooks.current_step({"sample_sigmas": torch.tensor(seen[0]), "sigmas": torch.tensor([sig])})
        assert where == (i, 4)


def test_the_whole_schedule_lives_where_the_stage_schedule_does():
    from ..stages import FULL, keep_whole_schedule

    class Guider:
        pass

    guider, extra = Guider(), {"model_options": {}}
    setattr(guider, FULL, torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64))
    stage = torch.zeros(2, device="meta")
    keep_whole_schedule(lambda *a, **k: None, guider, stage, extra)
    got = extra["model_options"]["transformer_options"]["sample_sigmas"]
    assert got.device == stage.device and got.dtype == stage.dtype


@pytest.fixture
def upscaler_file(tmp_path, monkeypatch):
    import folder_paths
    from safetensors.torch import save_file
    from modules.models.minimax_h3.latent_upscaler import H3LatentResizer3D
    torch.manual_seed(0)
    net = H3LatentResizer3D(channels=32, in_blocks=1, out_blocks=1)
    save_file(net.state_dict(), str(tmp_path / "h3_up.safetensors"))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "latent_upscale_models",
                        ([str(tmp_path)], {".safetensors"}))
    folder_paths.filename_list_cache.pop("latent_upscale_models", None)
    from modules.sampling.two_stage import stages
    stages._CACHE.clear()
    return "h3_up.safetensors"


def test_the_latent_upscaler_hands_over_the_full_grid(model, upscaler_file):
    from modules.sampling.two_stage import stages
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2,
                                    "resize": "upscaler", "upscaler": upscaler_file})
    assert "enlarged by h3_up.safetensors" in note
    assert calls == [(4, 4), (4, 4), (8, 8), (8, 8)]
    video, _audio = out.unbind()
    assert video.shape == (1, 24, 2, 8, 8) and torch.isfinite(video).all()
    first = stages._CACHE["model"]
    _run(model, {"enabled": True, "size": 0.5, "steps": 2, "resize": "upscaler", "upscaler": upscaler_file})
    assert stages._CACHE["model"] is first                  # loaded once, kept while it is the chosen method
    _run(model, {"enabled": True, "size": 0.5, "steps": 2, "resize": "lanczos"})
    assert not stages._CACHE                                # switched away: gone from memory
    _run(model, {"enabled": True, "size": 0.5, "steps": 2, "resize": "upscaler", "upscaler": upscaler_file})
    assert stages._CACHE
    _run(model, {"enabled": False})
    assert not stages._CACHE                                # Two stages off: gone too


def test_a_ratio_that_does_not_fit_is_trimmed_to_the_exact_grid(upscaler_file):
    from modules.sampling.two_stage import stages
    net = stages._upscaler(upscaler_file)
    video = torch.randn(1, 24, 2, 6, 10)
    out = stages.enlarge(video, 9, 15, net)                 # 1.5x: the net works in even sizes
    assert out.shape == (1, 24, 2, 9, 15) and out.dtype == video.dtype
    assert stages.enlarge(video, 6, 10, net) is video


def test_a_missing_upscaler_falls_back_to_bicubic(model, upscaler_file):
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2,
                                    "resize": "upscaler", "upscaler": "gone.safetensors"})
    assert calls == [(4, 4), (4, 4), (8, 8), (8, 8)] and torch.isfinite(out.unbind()[0]).all()


def test_the_upscaler_follows_the_latents_dtype(upscaler_file):
    from modules.sampling.two_stage import stages
    net = stages._upscaler(upscaler_file)
    video = torch.randn(1, 24, 2, 4, 4, device="cpu", dtype=torch.bfloat16)
    out = stages.enlarge(video, 8, 8, net)
    assert out.dtype == torch.bfloat16 and out.device == video.device


def test_the_upscaler_list_is_read_again_when_settings_open(upscaler_file, tmp_path):
    from modules.sampling import two_stage
    from safetensors.torch import save_file
    assert [o["value"] for o in two_stage.PROVIDES["setting_options"]()["upscaler"]] == [upscaler_file]
    save_file({"x": torch.zeros(1)}, str(tmp_path / "later.safetensors"))
    import folder_paths
    folder_paths.filename_list_cache.pop("latent_upscale_models", None)
    now = [o["value"] for o in two_stage.PROVIDES["setting_options"]()["upscaler"]]
    assert "later.safetensors" in now


@pytest.mark.parametrize("method", ["bicubic", "mitchell", "catmull-rom", "lanczos", "bislerp", "bilinear", "area", "nearest-exact"])
def test_every_plain_method_reaches_the_full_grid_and_keeps_dtype(method):
    from modules.sampling.two_stage import stages
    video = torch.randn(1, 24, 2, 5, 7).to(torch.bfloat16)
    out = stages.resize_video(video, 9, 13, method)
    assert out.shape == (1, 24, 2, 9, 13) and out.dtype == torch.bfloat16 and out.device == video.device
    assert torch.isfinite(out.float()).all()


def test_lanczos_keeps_a_flat_latent_flat_and_is_not_8_bit():
    from modules.sampling.two_stage import stages
    flat = torch.full((1, 24, 2, 4, 4), -3.7)
    out = stages.resize_video(flat, 8, 8, "lanczos")
    assert torch.allclose(out, flat.new_full(out.shape, -3.7), atol=1e-5)      # values outside 0..1 survive


def test_a_chosen_method_runs_through_a_whole_staged_run(model):
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2, "resize": "lanczos"})
    assert "enlarged by lanczos" in note and calls == [(4, 4), (4, 4), (8, 8), (8, 8)]
    assert torch.isfinite(out.unbind()[0]).all()


def test_flat_stays_flat_for_the_cubics_too():
    from modules.sampling.two_stage import stages
    flat = torch.full((1, 24, 2, 4, 4), 2.5)
    for method in ("mitchell", "catmull-rom"):
        out = stages.resize_video(flat, 7, 9, method)
        assert torch.allclose(out, flat.new_full(out.shape, 2.5), atol=1e-5)


@pytest.mark.parametrize("size", [0.4, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("grid", [(18, 31), (18, 32), (20, 36), (36, 62), (36, 64), (30, 17), (12, 12)])
def test_the_first_stage_keeps_the_shape_of_the_full_picture(grid, size):
    from modules.sampling.two_stage.stages import small_grid
    h, w = grid
    h1, w1 = small_grid(h, w, size)
    assert h1 % 2 == 0 and w1 % 2 == 0 and 2 <= h1 <= h and 2 <= w1 <= w
    assert abs((w1 / h1) / (w / h) - 1) < 0.1
    assert abs(h1 * w1 / (h * w) - size * size) < 0.2


def test_backing_up_starts_the_full_size_stage_noisier_and_keeps_the_rest():
    from modules.sampling.two_stage.stages import backed_up
    sigmas = torch.tensor([1.0, 0.9, 0.7, 0.4, 0.0], dtype=torch.bfloat16)
    same = backed_up(sigmas, 2, 0.0)
    assert same.tolist() == sigmas[2:].tolist()
    half = backed_up(sigmas, 2, 0.5)
    assert abs(float(half[0]) - 0.8) < 0.01 and half[1:].tolist() == sigmas[3:].tolist()
    assert half.dtype == sigmas.dtype and sigmas[2] == 0.7                 # the original schedule is not touched
    far = float(backed_up(sigmas, 2, 5.0)[0])
    assert far < float(sigmas[1]) and far > float(sigmas[2])                # never as far back as the previous step's own sigma: two steps with one noise level cannot be told apart
    from core import dit_hooks
    schedule = torch.cat([sigmas[:2], backed_up(sigmas, 2, 1.0)])           # the slider's far end
    assert [dit_hooks.current_step({"sample_sigmas": schedule, "sigmas": schedule[i:i + 1]})[0] for i in range(len(schedule) - 1)] == list(range(len(schedule) - 1))


def test_a_staged_run_with_backing_up_still_finishes(model):
    note, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2, "back_up": 0.5})
    assert calls == [(4, 4), (4, 4), (8, 8), (8, 8)] and torch.isfinite(out.unbind()[0]).all()


# ---- LoRAs meant for one stage ----------------------------------------------------------------------------------

def _stage_lora_run(model, monkeypatch, stage, values=None):
    """A LoRA file in the Diffusers layout, through the loader node, then a staged run. -> per forward call: (grid, whether
    the weight the LoRA aims at holds its change)."""
    import comfy.samplers
    import comfy.utils
    import folder_paths
    from comfy.nested_tensor import NestedTensor
    from modules.loaders.lora import nodes
    from modules.sampling.two_stage import install

    gen = torch.Generator().manual_seed(3)
    lora = {"transformer.transformer_blocks.0.ff.net.2.lora_A.weight": torch.randn(4, 64, generator=gen),
            "transformer.transformer_blocks.0.ff.net.2.lora_B.weight": torch.randn(64, 4, generator=gen)}
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda kind, name: f"/fake/{name}")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda p, **kw: dict(lora))
    out = nodes.FunUILoraLoader.execute(model=model, lora_name="x.safetensors", strength_model=1.0, apply_to_stage=stage)
    loaded = out.result[0]

    model.unpatch_model(unpatch_weights=True)       # an earlier run leaves its patches in the shared weights until the next load
    patched = loaded.clone()
    install(patched, values or {"enabled": True, "size": 0.5, "steps": 2}, "funui.two_stage")
    layer = patched.model.diffusion_model.blocks[0].mlp.fc2
    plain = layer.weight.detach().clone()
    seen = []
    patched.model.diffusion_model.register_forward_pre_hook(
        lambda m, a: seen.append((tuple(a[0][0].shape[-2:]) if isinstance(a[0], (list, tuple)) else tuple(a[0].shape[-2:]),
                                  not torch.equal(layer.weight.detach(), plain))))
    guider = comfy.samplers.CFGGuider(patched)
    cond = [[torch.randn(1, 5, 48), {}]]
    guider.set_conds(cond, cond)
    guider.set_cfg(1.0)
    latent = NestedTensor((torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 3)))
    noise = NestedTensor((torch.randn(1, 24, 2, 8, 8), torch.randn(1, 32, 2, 3)))
    result = guider.sample(noise, latent, comfy.samplers.sampler_object("euler"), torch.tensor((1.0, 0.9, 0.7, 0.3, 0.0)),
                           seed=1, disable_pbar=True)
    assert all(torch.isfinite(t).all() for t in result.unbind())
    assert guider.model_patcher is patched, "the guider must be handed back its own model"
    return seen


def test_a_lora_for_the_second_stage_works_only_there(model, monkeypatch):
    seen = _stage_lora_run(model, monkeypatch, "Second")
    assert seen == [((4, 4), False), ((4, 4), False), ((8, 8), True), ((8, 8), True)]


def test_a_lora_for_the_first_stage_works_only_there(model, monkeypatch):
    seen = _stage_lora_run(model, monkeypatch, "First")
    assert seen == [((4, 4), True), ((4, 4), True), ((8, 8), False), ((8, 8), False)]


def test_a_lora_for_both_works_in_both(model, monkeypatch):
    seen = _stage_lora_run(model, monkeypatch, "Both")
    assert [applied for _grid, applied in seen] == [True] * 4


def test_the_stage_lora_leaves_the_loaded_model_as_it_found_it(model, monkeypatch):
    _stage_lora_run(model, monkeypatch, "Second")
    assert not model.patches


def test_a_stage_lora_is_not_applied_when_two_stages_is_off_and_it_is_said(model, monkeypatch):
    import modules.sampling.two_stage as two
    said = []
    monkeypatch.setattr(two.log, "once", lambda key, level, source, message: said.append(message))
    seen = _stage_lora_run(model, monkeypatch, "Second", values={"enabled": False})
    assert all(not applied for _g, applied in seen) and any("not applied" in m for m in said)


def test_an_error_between_the_stages_leaves_the_guider_as_it_was_found(model, monkeypatch):
    """The guider can be cached by ComfyUI across runs: a failed enlarge must not leave it on the stage-1 model."""
    import comfy.samplers
    from comfy.nested_tensor import NestedTensor
    from modules.sampling.two_stage import install, stages
    patched = model.clone()
    install(patched, {"enabled": True, "size": 0.5, "steps": 2}, "funui.two_stage")
    guider = comfy.samplers.CFGGuider(patched)
    cond = [[torch.randn(1, 5, 48), {}]]
    guider.set_conds(cond, cond)
    guider.set_cfg(1.0)
    before = guider.model_patcher

    def boom(*_a, **_k):
        raise RuntimeError("enlarge failed")
    monkeypatch.setattr(stages, "enlarge", boom)
    noise = NestedTensor((torch.randn(1, 24, 2, 8, 8), torch.randn(1, 32, 2, 3)))
    latent = NestedTensor((torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 3)))
    with pytest.raises(RuntimeError, match="enlarge failed"):
        guider.sample(noise, latent, comfy.samplers.sampler_object("euler"), torch.tensor((1.0, 0.9, 0.7, 0.3, 0.0)),
                      seed=1, disable_pbar=True)
    assert guider.model_patcher is before
    assert getattr(guider, stages.FULL, None) is None and getattr(guider, "funui_stage", None) is None


def test_a_removed_latent_upscaler_file_does_not_refuse_the_render(comfyui, monkeypatch):
    import json
    import folder_paths
    from core.routes import refresh_options
    from modules.sampling.modifiers.nodes import FunUIModifierSettings
    files = {"latent_upscale_models": ["h3_up.safetensors"]}
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda name: list(files.get(name, [])))
    refresh_options()
    payload = json.dumps({"two_stage": {"enabled": True, "resize": "upscaler", "upscaler": "h3_up.safetensors"}})
    assert FunUIModifierSettings.validate_inputs(payload) is True
    files["latent_upscale_models"] = []
    refresh_options()
    assert FunUIModifierSettings.validate_inputs(payload) is True      # gone: Bicubic with a warning (stages.py), never a refusal


def test_a_stage_lora_is_said_not_applied_when_two_stages_is_not_running_at_all(model, monkeypatch):
    import comfy.utils
    import folder_paths
    from core import log
    from core import registry as registry_mod
    from modules.loaders.lora import nodes
    from modules.sampling.modifiers.nodes import FunUILoadModifiers
    gen = torch.Generator().manual_seed(3)
    lora = {"transformer.transformer_blocks.0.ff.net.2.lora_A.weight": torch.randn(4, 64, generator=gen),
            "transformer.transformer_blocks.0.ff.net.2.lora_B.weight": torch.randn(64, 4, generator=gen)}
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda kind, name: f"/fake/{name}")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda p, **kw: dict(lora))
    loaded = nodes.FunUILoraLoader.execute(model=model, lora_name="x.safetensors", strength_model=1.0, apply_to_stage="First").result[0]
    monkeypatch.setitem(registry_mod.current().specs["two_stage"].provides, "modifier", lambda patcher, values, key: None)   # the module did not install
    said = []
    monkeypatch.setattr(log, "once", lambda key, level, title, text: said.append((key, text)))
    FunUILoadModifiers.execute(loaded, {"two_stage": {"enabled": True}})
    assert any(k == "two_stage:stage_loras_off" and "not applied" in t for k, t in said)


def test_the_full_size_stage_can_use_its_own_sampler_and_scheduler(model):
    base = {"enabled": True, "size": 0.5, "steps": 2, "back_up": 0.0}
    _n, _o, plain = _run(model, base)
    _n, _o, heun = _run(model, {**base, "sampler2": "heun"})
    assert plain == [(4, 4), (4, 4), (8, 8), (8, 8)]
    assert heun[:2] == [(4, 4), (4, 4)] and len(heun) > len(plain)          # heun calls the model twice on the steps that move
    same = _run(model, {**base, "sampler2": "", "scheduler2": ""})[2]
    assert same == plain                                                    # "same as the first stage" changes nothing
    seen = []
    note = _run(model, {**base, "scheduler2": "karras"}, seen=seen)[0]
    assert "karras" in note and seen[0][:3] == pytest.approx([1.0, 0.9, 0.7]) and seen[-1][-1] == 0.0
    assert seen[-1][3] != pytest.approx(0.3)                                # the last steps follow karras, not the given curve
    _run(model, {**base, "scheduler2": "no_such_scheduler", "sampler2": "no_such_sampler"})       # an unknown name is the first stage's


def test_a_scheduler_that_cannot_join_the_hand_over_falls_back(monkeypatch):
    import comfy.samplers
    from modules.sampling.two_stage.stages import second_schedule
    monkeypatch.setattr(comfy.samplers, "calculate_sigmas", lambda ms, name, n: torch.linspace(0.2, 0.0, n + 1))
    second = torch.tensor([0.8, 0.3, 0.0], dtype=torch.float64)
    out = second_schedule(None, "x", torch.tensor([1.0, 0.9, 0.7, 0.3, 0.0]), 2, second)
    assert out[0] == 0.8 and out.dtype == torch.float64 and bool((out[1:] < out[:-1]).all())


def test_a_named_start_level_sets_the_full_size_stage_noise_and_ignores_a_lower_one():
    from modules.sampling.two_stage.stages import backed_up
    sigmas = torch.tensor([1.0, 0.9, 0.7, 0.4, 0.0], dtype=torch.float32)
    assert abs(float(backed_up(sigmas, 2, 0.0, 0.8)[0]) - 0.8) < 1e-6 and backed_up(sigmas, 2, 0.0, 0.8)[1:].tolist() == sigmas[3:].tolist()
    assert abs(float(backed_up(sigmas, 2, 0.5, 0.8)[0]) - 0.8) < 1e-6              # it wins over the back-up amount
    assert backed_up(sigmas, 2, 0.5, 0.5).tolist() == backed_up(sigmas, 2, 0.5).tolist()      # below where the first stage stopped: unchanged
    assert float(backed_up(sigmas, 2, 0.0, 1.0)[0]) < float(sigmas[1])                # never as far back as the previous step


def test_an_ltx_upscaler_picked_on_another_model_says_so_and_is_not_run(model, monkeypatch):
    from modules.sampling.two_stage import stages
    monkeypatch.setattr(stages, "_upscaler", lambda name: __import__('types').SimpleNamespace(model=type("LatentUpsampler", (), {})()))
    said = []
    monkeypatch.setattr(stages.log, "warning", lambda title, msg: said.append(msg))
    _run(model, {"enabled": True, "size": 0.5, "steps": 2, "resize": "upscaler", "upscaler": "ltx-x2.safetensors"})
    assert any("made for LTX" in m for m in said)


def test_the_full_size_count_is_the_count_set_even_when_the_finishing_stage_has_more_steps_than_the_schedule(model):
    sigmas = (1.0, 0.9, 0.7, 0.3, 0.0)                                      # 4 steps
    for first, refine in [(2, 4), (4, 4), (2, 6)]:
        note, _out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": first, "finish_first": True, "refine_steps": refine, "back_up": 0.0}, sigmas=sigmas)
        assert calls == [(4, 4)] * first + [(8, 8)] * refine, (first, refine, calls)
        assert f"then {refine} at the full" in note


def test_a_start_level_that_is_not_used_as_set_is_said(model, monkeypatch):
    from modules.sampling.two_stage import stages
    said = []
    monkeypatch.setattr(stages.log, "once", lambda key, level, title, text: said.append(text))
    base = {"enabled": True, "size": 0.5, "steps": 2, "back_up": 0.5}
    _run(model, {**base, "start_sigma": 0.6})                               # below where the first stage stopped (0.70)
    assert any("start level 0.6 not used" in m and "back-up" in m for m in said), said
    said.clear()
    _run(model, {**base, "start_sigma": 0.95, "back_up": 0.0})              # capped short of the previous step
    assert any("start level 0.95 not used" in m and "just short" in m for m in said), said
    said.clear()
    _run(model, {**base, "start_sigma": 0.8})                               # used as set: nothing to say
    assert not said, said


def test_an_h3_upscaler_on_an_ltx_run_is_refused_before_stage_one_not_after(model, monkeypatch):
    from modules.sampling.two_stage import stages
    monkeypatch.setattr(stages, "takes_picture", lambda guider: True)       # an LTX model
    monkeypatch.setattr(stages, "_upscaler", lambda name: __import__("types").SimpleNamespace(model=type("H3LatentResizer3D", (), {})()))
    said = []
    monkeypatch.setattr(stages.log, "warning", lambda title, msg: said.append(msg))
    _n, out, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2, "resize": "upscaler", "upscaler": "h3-x2.safetensors"})
    assert any("not made for LTX" in m for m in said), said
    assert calls == [(4, 4), (4, 4), (8, 8), (8, 8)] and torch.isfinite(out.unbind()[0]).all()


def test_an_upscaler_that_fails_on_the_latent_does_not_lose_the_run(monkeypatch):
    from modules.sampling.two_stage import stages
    import modules.latent.second_pass.nodes as sp
    monkeypatch.setattr(sp, "run_upscaler", lambda up, video, ratio: (_ for _ in ()).throw(ValueError("statistics are 24-channel and the latent is 128-channel")))
    said = []
    monkeypatch.setattr(stages.log, "warning", lambda title, msg: said.append(msg))
    out = stages.enlarge(torch.zeros(1, 24, 2, 4, 4), 8, 8, upscaler=__import__("types").SimpleNamespace(model=object()))
    assert out.shape[-2:] == (8, 8) and any("bicubic instead" in m for m in said)


def test_guide_frames_skipping_two_stages_is_a_warning_not_a_quiet_line(model, monkeypatch):
    from modules.sampling.two_stage import stages
    monkeypatch.setattr(stages, "_why_not", lambda *a: "the shot has guide frames placed on the full picture")
    said = []
    monkeypatch.setattr(stages.log, "once", lambda key, level, title, text: said.append((level, text)))
    _n, _o, calls = _run(model, {"enabled": True, "size": 0.5, "steps": 2})
    assert said and said[0][0] == stages.log.WARNING and "guide frames" in said[0][1]
    assert calls == [(8, 8)] * 4                                            # the run went on at full size


def test_a_full_size_scheduler_with_another_step_count_is_said_and_the_first_curve_is_used(monkeypatch):
    import comfy.samplers
    from modules.sampling.two_stage import stages
    monkeypatch.setattr(comfy.samplers, "calculate_sigmas", lambda ms, name, n: torch.linspace(1.0, 0.0, n + 2))      # one value too many
    said = []
    monkeypatch.setattr(stages.log, "once", lambda key, level, title, text: said.append(text))
    second = torch.tensor([0.8, 0.3, 0.0])
    out = stages.second_schedule(None, "ddim_uniform", torch.tensor([1.0, 0.9, 0.7, 0.3, 0.0]), 2, second)
    assert out.tolist() == second.tolist() and any("another number of steps" in m for m in said)


def test_the_whole_range_follows_the_device_of_the_sigmas():
    import torch
    from .. import stages
    out = stages.whole_range(torch.linspace(1, 0, 8, device="meta"), 5)
    assert out.device.type == "meta" and out.shape[0] == 6
