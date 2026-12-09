"""The Steppe H3 video upscaler: file reading, the doubling, the same numbers as ComfyUI-Steppe's own code, and Two stages finishing with it."""

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors")

from safetensors.torch import save_file

from backend.hooks import RunHooks
from backend.sampling import steppers
from engine.models.h3 import sampling as S
from engine.models.h3 import server as h3
from engine.modules.two_stage import steppe as _pkg  # noqa: F401
from engine.modules.two_stage.server import Stages
from engine.modules.two_stage.steppe import load as L
from engine.modules.two_stage.steppe import network as N
from engine.modules.two_stage.steppe import sampling as SS

TINY = dict(width=32, depth=2, head_dim=16, condition_dim=32, spatiotemporal_every=2)


def tiny_file(tmp_path, kind="multistep_student", space="h3_video", name="tiny.safetensors"):
    torch.manual_seed(0)
    model = N.H3VideoUpscalerTransformer(N.H3VideoConfig(**TINY), guided=kind == "multistep_student")
    for p in model.parameters():
        p.data.normal_(0, 0.05)
    model.residual_mean.normal_()
    model.residual_std.fill_(1.2)
    meta = {"steppe.format": "1", "steppe.name": "tiny", "steppe.latent_space": space, "steppe.kind": kind, "steppe.model_config": json.dumps(TINY)}
    path = tmp_path / name
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path), metadata=meta)
    return path


def test_a_steppe_file_is_read_and_a_wrong_one_says_what_it_is(tmp_path):
    ok = tiny_file(tmp_path)
    assert L.is_h3_video_upscaler(ok) == ""
    assert "another VAE" in L.is_h3_video_upscaler(tiny_file(tmp_path, space="wan_2_1", name="wan.safetensors"))
    plain = tmp_path / "plain.safetensors"
    save_file({"a": torch.zeros(1)}, str(plain))
    assert "no Steppe metadata" in L.is_h3_video_upscaler(plain)
    with pytest.raises(ValueError, match="not a Steppe model file"):
        L.load(plain)


def test_the_loaded_model_doubles_size_frame_rate_or_both(tmp_path):
    up = L.load(tiny_file(tmp_path), torch.float32)
    x = torch.randn(1, 24, 7, 4, 6)
    both = up.upscale(x, SS.UpscaleSettings(spatial=True, temporal=True))
    assert both.shape == (1, 24, 12, 8, 12)               # 22 pixel frames become 39: 7 latents become 12
    assert up.upscale(x, SS.UpscaleSettings(spatial=True)).shape == (1, 24, 7, 8, 12)
    assert up.upscale(x, SS.UpscaleSettings(spatial=False, temporal=True)).shape == (1, 24, 12, 4, 6)
    assert torch.equal(up.upscale(x, SS.UpscaleSettings(seed=3)), up.upscale(x, SS.UpscaleSettings(seed=3)))      # the seed fixes the noise
    with pytest.raises(ValueError, match="4 steps|1 to 4"):
        up.upscale(x, SS.UpscaleSettings(steps=9))


def test_an_odd_grid_is_padded_and_cropped_back():
    net = N.H3VideoUpscalerTransformer(N.H3VideoConfig(**TINY), guided=True).eval()
    up = L.SteppeUpscaler(net, {"kind": "multistep_student", "name": "t"})
    out = up.upscale(torch.randn(1, 24, 2, 5, 7), SS.UpscaleSettings(spatial=True))
    assert out.shape == (1, 24, 2, 10, 14)


def test_the_port_gives_the_same_numbers_as_comfyui_steppe():
    """Bit for bit against the original package, when a copy of it is on this machine."""
    original = Path("/home/user/steppe_src/ComfyUI-Steppe")
    if not (original / "steppe").is_dir():
        pytest.skip("no ComfyUI-Steppe checkout to compare with")
    sys.path.insert(0, str(original))
    try:
        import steppe.h3_video_transformer as O
        import steppe.latent_spaces as OL
        import steppe.sampling as OS
    finally:
        sys.path.remove(str(original))
    torch.manual_seed(0)
    for guided in (True, False):
        old = O.H3VideoUpscalerTransformer(O.H3VideoConfig(**TINY), guided=guided).eval()
        for p in old.parameters():
            p.data.normal_(0, 0.05)
        old.residual_mean.normal_()
        old.residual_std.fill_(1.2)
        new = N.H3VideoUpscalerTransformer(N.H3VideoConfig(**TINY), guided=guided).eval()
        new.load_state_dict(old.state_dict())
        lat = torch.randn(1, 24, 7, 6, 8)
        steps, shift = (3, 1.0) if guided else (3, 2.0)
        for sp, tp in ((True, False), (False, True), (True, True)):
            a = OS.upscale_latents(old, OL.MINIMAX_H3_VIDEO, lat, OS.UpscaleSettings(spatial=sp, temporal=tp, steps=steps, shift=shift, noise_scale=1.0, seed=3), "cpu")
            b = SS.upscale_latents(new, lat, SS.UpscaleSettings(spatial=sp, temporal=tp, steps=steps, shift=shift, noise_scale=1.0, seed=3), "cpu")
            assert torch.equal(a, b)


class Denoiser:
    dtype = torch.float32
    sigma_shift_video = sigma_shift_audio = 1.0

    def __init__(self):
        self.calls, self.draft = [], []

    def preprocess_text_embeds(self, t):
        return t

    def __call__(self, xv, xa, sigma, text, payload, **kw):
        from backend import quant
        self.calls.append(tuple(xv.shape[-2:]))
        self.draft.append(quant._DRAFT["on"])
        return [torch.zeros_like(xv), torch.zeros_like(xa)]


def stages_with(tmp_path, **settings):
    import contextlib
    net = L.load(tiny_file(tmp_path), torch.float32)
    base = {"finish_by": "steppe", "steppe_size": True, "steppe_frames": False}
    st = Stages({**base, **settings}, lambda t: None, steppe=(net, contextlib.nullcontext))
    st.values = {"steppe_sharpness": -1.0, "steppe_steps": 0}
    return st


def test_two_stages_with_steppe_draws_the_whole_run_small_and_never_samples_at_full_size(tmp_path):
    m = object.__new__(h3.H3)
    m.denoiser, m.sampling = Denoiser(), S.ModelSamplingAV()
    m.denoiser.fp4_draft = True
    hooks = RunHooks()
    seen = []
    hooks.add("step_after", lambda i, x, d: seen.append(i))
    shapes = [torch.Size([1, 24, 7, 8, 12]), torch.Size([1, 32, 7, 5])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    st = stages_with(tmp_path)
    notes = []
    v, a = m.denoise(cond, shapes, 1, torch.linspace(1, 0, 5), steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                     state=hooks.state, run_hooks=hooks, stages=st, note=notes.append)
    assert set(m.denoiser.calls) == {(4, 6)} and len(m.denoiser.calls) == 4         # all four steps at half the size
    assert seen == [0, 1, 2, 3] and hooks.state.steps == 4
    assert m.denoiser.draft == [False] * 4                                          # the fp4 draft is for a first stage that a second one corrects
    assert v.shape[-2:] == (4, 6) and a.shape == shapes[1]
    big, doubled = st.steppe_finish(v, 8, 12, seed=1)
    assert big.shape == (1, 24, 7, 8, 12) and doubled is False


def test_steppe_can_double_only_the_frame_rate_and_the_run_then_keeps_its_size(tmp_path):
    st = stages_with(tmp_path, steppe_size=False, steppe_frames=True)
    assert st.plan(torch.linspace(1, 0, 5), 8, 12) is None
    video = torch.randn(1, 24, 7, 8, 12)
    out, doubled = st.steppe_finish(video, 8, 12)
    assert out.shape == (1, 24, 12, 8, 12) and doubled is True


def test_an_odd_grid_is_drawn_at_the_next_even_half_and_cropped_to_the_asked_size(tmp_path):
    st = stages_with(tmp_path)
    plan = st.plan(torch.linspace(1, 0, 5), 9, 13)
    assert plan["grid"] == (6, 8) and plan["steppe"] and plan["second"] is None
    out, _ = st.steppe_finish(torch.randn(1, 24, 2, 6, 8), 9, 13)
    assert out.shape == (1, 24, 2, 9, 13)


def test_a_clip_too_short_for_the_frame_rate_keeps_its_frames_and_says_so(tmp_path):
    notes = []
    st = stages_with(tmp_path, steppe_size=False, steppe_frames=True)
    st.note = notes.append
    video = torch.randn(1, 24, 2, 8, 12)
    out, doubled = st.steppe_finish(video, 8, 12)
    assert doubled is False and torch.equal(out, video) and "not doubled" in notes[-1]


def test_the_settings_show_only_what_the_chosen_finish_uses():
    from engine.modules import two_stage as ts
    for key in ("size", "steps", "refine_steps", "back_up", "sampler2"):
        assert ts.SETTINGS[key]["when"]["finish_by"] == "sampling", key
    for key in ("steppe_file", "steppe_size", "steppe_frames", "steppe_sharpness", "steppe_steps"):
        assert ts.SETTINGS[key]["when"]["finish_by"] == "steppe", key
    assert ts.SETTINGS["finish_by"]["default"] == "sampling"           # a run saved before this setting finishes as it always did


def test_the_released_files_with_the_research_metadata_are_read_too(tmp_path):
    """The Hugging Face files carry architecture / vae / model_config, not steppe.* keys (read from the real header)."""
    torch.manual_seed(0)
    model = N.H3VideoUpscalerTransformer(N.H3VideoConfig(**TINY), guided=True)
    meta = {"architecture": "H3VideoMultistepStudentTransformer", "weights": "raw", "vae": "h3_video", "model_config": json.dumps(TINY), "step": "1090"}
    path = tmp_path / "steppe_h3_video_259M_4step.safetensors"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path), metadata=meta)
    assert L.is_h3_video_upscaler(path) == ""
    assert L.read_info(path)["kind"] == "multistep_student"
    up = L.load(path, torch.float32)
    assert up.distilled and up.upscale(torch.randn(1, 24, 2, 4, 4), SS.UpscaleSettings()).shape == (1, 24, 2, 8, 8)
    base = dict(meta, architecture="H3VideoUpscalerTransformer")
    path2 = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in N.H3VideoUpscalerTransformer(N.H3VideoConfig(**TINY), guided=False).state_dict().items()}, str(path2), metadata=base)
    assert L.read_info(path2)["kind"] == "flow"
    other = tmp_path / "wan.safetensors"
    save_file({"a": torch.zeros(1)}, str(other), metadata=dict(meta, vae="wan_2_1"))
    assert "another VAE" in L.is_h3_video_upscaler(other)
