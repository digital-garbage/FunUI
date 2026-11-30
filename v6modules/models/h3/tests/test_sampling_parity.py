"""sampling.py against ComfyUI's sampling classes, and the whole sampler-facing path
(process_latent_in/out, extra_conds, apply_model) against dit.py driven the way a FunUI sampler would."""

import types

import pytest
import torch

from .ref import TINY, TOL, comfy, dit, randomize, rnd
from v6modules.models.h3 import sampling as S

import comfy.model_base as mb  # noqa: E402
import comfy.model_sampling as cms  # noqa: E402
import comfy.supported_models as sm  # noqa: E402
import comfy.utils as cu  # noqa: E402
import comfy.ldm.minimax.model as cm  # noqa: E402
import comfy.ldm.minimax.sampling as cs  # noqa: E402

CPU = torch.device("cpu")
RESULTS = {}


def record(name, d):
    RESULTS[name] = max(float(d), RESULTS.get(name, 0.0))
    assert d <= TOL, f"{name}: max abs diff {d}"


def diff(a, b):
    return float((a - b).abs().max())


# plain math

def test_constants_match():
    assert S.FRAME_PER_TOKEN == cm.FRAME_PER_TOKEN
    assert S.FRAME_RESCALE == cm.FRAME_RESCALE
    assert S.VISUAL_COND_TIMESTEP == cm.VISUAL_COND_TIMESTEP
    assert S.AUDIO_COND_TIMESTEP == cm.AUDIO_COND_TIMESTEP


def test_time_shift_and_grid():
    xs = torch.linspace(0.0, 1.0, 41)
    for a, b in ((12.0, 3.0), (3.0, 12.0), (1.0, 12.0), (1.0, 3.0), (8.0, 2.0)):
        assert torch.equal(S.time_shift_sigma(xs, a, b), cm.time_shift_sigma(xs, a, b))
        assert S.time_shift_sigma(0.37, a, b) == cm.time_shift_sigma(0.37, a, b)
    for n in (1, 2, 4, 8):
        for shift in (12.0, 3.0, 1.0):
            assert S.pdd_grid(n, shift) == cm.pdd_grid(n, shift)
    for alpha in (1.0, 3.0, 12.0):
        assert torch.equal(S.time_snr_shift(alpha, xs), cms.time_snr_shift(alpha, xs))


def test_audio_schedule_roundtrip():
    # audio sigma at the video endpoints, and the carry used by the sampler
    assert float(S.time_shift_sigma(torch.tensor(1.0), 12.0, 3.0)) == pytest.approx(1.0)
    assert float(S.time_shift_sigma(torch.tensor(0.0), 12.0, 3.0)) == 0.0
    assert S.audio_scale_for(12.0, 3.0) == 4.0 and S.audio_scale_for(12.0, None) == 1.0


def _config(extra=None, image=False):
    cfg = dict(TINY, image_model="minimax_h3_image" if image else "minimax_h3")
    if image:
        cfg.pop("audio_latents_dim")
    cfg.update(extra or {})
    return cfg


def test_model_sampling_av():
    conf = sm.MiniMaxH3(_config())
    ref = mb.model_sampling(conf, mb.ModelType.FLOW_AV)
    mine = S.ModelSamplingAV(**{"shift": conf.sampling_settings["shift"], "audio_shift": conf.sampling_settings["audio_shift"]})
    assert (ref.shift, ref.audio_shift, ref.audio_scale) == (mine.shift, mine.audio_shift, mine.audio_scale) == (12.0, 3.0, 4.0)
    assert torch.equal(ref.sigmas, mine.sigmas)
    assert float(ref.sigma_min) == float(mine.sigma_min) and float(ref.sigma_max) == float(mine.sigma_max)
    sig = torch.tensor([0.9])
    ts = torch.tensor([1.0, 500.0, 999.5, 0.0])
    assert torch.equal(ref.timestep(sig), mine.timestep(sig))
    assert torch.equal(ref.sigma(ts), mine.sigma(ts))
    for p in (-0.1, 0.0, 0.25, 0.9, 1.0, 1.5):
        assert ref.percent_to_sigma(p) == mine.percent_to_sigma(p)
    noise, lat = rnd(1, 1, 50, seed=3), rnd(1, 1, 50, seed=4)
    for s in (torch.tensor([0.6]), torch.tensor([1.0])):
        assert torch.equal(ref.noise_scaling(s, noise, lat), mine.noise_scaling(s, noise, lat))
        assert torch.equal(ref.calculate_denoised(s, noise, lat), mine.calculate_denoised(s, noise, lat))
        assert torch.equal(ref.calculate_input(s, noise), mine.calculate_input(s, noise))
    s = torch.tensor([0.6])
    assert torch.equal(ref.inverse_noise_scaling(s, lat), mine.inverse_noise_scaling(s, lat))
    # no audio shift: scale is 1
    assert S.ModelSamplingAV(audio_shift=None).audio_scale == mb.model_sampling(
        types.SimpleNamespace(sampling_settings={"shift": 12.0}), mb.ModelType.FLOW_AV).audio_scale == 1.0


def test_model_sampling_image():
    grid = [1.0, 0.8, 0.5, 0.2, 0.0]
    conf = types.SimpleNamespace(unet_config={"pdd_sigmas": grid}, sampling_settings={})
    ref = cs.MiniMaxH3ImageModelSampling(conf)
    mine = S.ModelSamplingImage(grid)
    assert torch.equal(ref.sigmas, mine.sigmas)
    ts = torch.tensor([0.0, 1.0, 250.0, 333.3, 500.0, 999.0, 1000.0, 1200.0])
    assert torch.equal(ref.sigma(ts), mine.sigma(ts))
    assert torch.equal(ref.timestep(torch.tensor([0.4])), mine.timestep(torch.tensor([0.4])))
    for p in (-0.2, 0.0, 0.1, 0.5, 0.77, 1.0, 2.0):
        assert ref.percent_to_sigma(p) == mine.percent_to_sigma(p)
    n, lat, s = rnd(1, 8, 1, 4, 4), rnd(1, 8, 1, 4, 4, seed=2), torch.tensor([0.5])
    assert torch.equal(ref.noise_scaling(s, n, lat), mine.noise_scaling(s, n, lat))
    assert torch.equal(ref.calculate_denoised(s, n, lat), mine.calculate_denoised(s, n, lat))
    assert mine.audio_scale == 1.0


def test_pack_unpack():
    v, a = rnd(1, 8, 3, 6, 6), rnd(1, 6, 2, 5, seed=2)
    p1, s1 = cu.pack_latents([v, a])
    p2, s2 = S.pack_latents([v, a])
    assert torch.equal(p1, p2) and s1 == s2
    for x, y in zip(cu.unpack_latents(p1, s1), S.unpack_latents(p2, s2)):
        assert torch.equal(x, y)
    assert torch.equal(S.unpack_latents(v, [v.shape])[0], v)


# the sampler-facing model_base path

def make_comfy_model(extra=None, image=False, seed=0):
    cfg = _config(extra, image)
    if image:
        cfg.setdefault("pdd_sigmas", [1.0, 0.0])
        conf = sm.MiniMaxH3Image(cfg)
    else:
        conf = sm.MiniMaxH3(cfg)
    conf.set_inference_dtype(torch.float32, None)
    model = (mb.MiniMaxH3Image if image else mb.MiniMaxH3)(conf, device=CPU)
    randomize(model.diffusion_model, seed)
    model.diffusion_model.requires_grad_(False).eval()
    ctor = {k: v for k, v in cfg.items()}
    mine = (dit.MiniMaxH3ImageModel if image else dit.MiniMaxH3Model)(**ctor)
    mine.load_state_dict(model.diffusion_model.state_dict(), strict=True)
    mine.requires_grad_(False).eval()
    return model, mine, conf


def comfy_conds(model, txt, shapes, noise, **kw):
    conds = model.extra_conds(cross_attn=txt, device=CPU, latent_shapes=shapes, noise=noise, **kw)
    return conds["c_crossattn"].cond, {k: v.cond for k, v in conds.items() if k != "c_crossattn"}


def run_pair_av(model, mine, ms, vl, al, sigma, txt, mask_full=None, seed=3, schedule=None, **cond):
    """One sampler step through ComfyUI's apply_model and through the FunUI path. Returns (comfy, mine) in the clean-latent domain."""
    shapes = [vl.shape, al.shape]
    packed, _ = cu.pack_latents([vl, al])
    model.latent_shapes = shapes
    noise = rnd(*packed.shape, seed=99)
    sig = torch.tensor([sigma], dtype=torch.float32)

    # ComfyUI
    mask_packed = cu.pack_latents(mask_full)[0] if mask_full is not None else None
    cross, extra = comfy_conds(model, txt, shapes, noise, seed=seed, denoise_mask=mask_packed,
                               **{"minimax_" + k: v for k, v in cond.items()})
    lat_in = model.process_latent_in(packed)
    x = model.model_sampling.noise_scaling(sig, noise, lat_in)
    topts = {"sample_sigmas": schedule} if schedule is not None else {}
    out_c = model.apply_model(x, sig, c_crossattn=cross, transformer_options=topts, **extra)
    out_c = model.process_latent_out(out_c)

    # FunUI
    scale = ms.audio_scale
    lat_in_m, _ = S.pack_latents([vl, S.scale_audio(al, scale)])
    assert torch.equal(lat_in_m, lat_in)
    noise_u = S.unpack_latents(noise, shapes)
    x_m = ms.noise_scaling(sig, noise, lat_in_m)
    assert torch.equal(x_m, x)
    xv, xa = S.unpack_latents(x_m, shapes)
    payload = dit.make_payload(keyframes=cond.get("keyframes"), refs=cond.get("refs"),
                               text_token_tags=cond.get("token_tags"), seed=seed, audio_scale=scale)
    masks = S.denoise_mask_values(*mask_full) if mask_full is not None else {}
    out = mine(xv, xa, sigma, mine.preprocess_text_embeds(txt), payload, sample_sigmas=schedule,
               sigma_shift_video=ms.shift, sigma_shift_audio=ms.audio_shift, **masks)
    out_m, _ = S.pack_latents(out)
    den = ms.calculate_denoised(sig, out_m, x_m)
    dv, da = S.unpack_latents(den, shapes)
    out_m = S.pack_latents([dv, S.scale_audio(da, 1.0 / scale)])[0]
    return out_c, out_m


def latents(t=3, h=6, w=6, a=5):
    return rnd(1, 8, t, h, w, seed=11), rnd(1, 6, 2, a, seed=12), rnd(1, 4, 48, seed=13)


@pytest.fixture(scope="module")
def av():
    model, mine, conf = make_comfy_model()
    ms = S.ModelSamplingAV()
    return model, mine, ms


@pytest.mark.parametrize("sigma", [1.0, 0.75, 0.3, 0.01, 0.0])
def test_apply_model_t2av(av, sigma):
    model, mine, ms = av
    vl, al, txt = latents()
    out_c, out_m = run_pair_av(model, mine, ms, vl, al, sigma, txt)
    record("apply_model_t2av", diff(out_c, out_m))


def test_apply_model_odd_size_and_frames(av):
    model, mine, ms = av
    vl, al, txt = latents(t=2, h=5, w=7, a=3)
    out_c, out_m = run_pair_av(model, mine, ms, vl, al, 0.5, txt)
    record("apply_model_odd", diff(out_c, out_m))


def test_apply_model_conditioning(av):
    model, mine, ms = av
    vl, al, txt = latents()
    kfs = [{"resolved_frame_index": 0, "latent": rnd(1, 8, 2, 6, 6, seed=60), "audio_latent": rnd(1, 6, 2, 3, seed=61)},
           {"resolved_frame_index": 6, "latent": rnd(1, 8, 1, 6, 6, seed=62)}]
    refs = [{"kind": "image", "latent": rnd(1, 8, 1, 6, 6, seed=63), "latent_h": 6, "latent_w": 6},
            {"kind": "video_audio", "latent": rnd(1, 8, 2, 4, 6, seed=64), "audio_latent": rnd(1, 6, 2, 5, seed=65),
             "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 5}]
    tags = torch.tensor([1, 0, 0, 1])
    for sigma in (1.0, 0.5, 0.02):
        out_c, out_m = run_pair_av(model, mine, ms, vl, al, sigma, txt, keyframes=kfs, refs=refs, token_tags=tags)
        record("apply_model_cond", diff(out_c, out_m))


def test_apply_model_masks(av):
    model, mine, ms = av
    vl, al, txt = latents()
    vm = torch.ones(1, 8, 3, 6, 6)
    vm[:, :, 0] = 0.0
    vm[:, :, 1, :3, :3] = 0.37
    am = torch.ones(1, 6, 2, 5)
    am[..., :2] = 0.0
    for sigma in (1.0, 0.6, 0.02):
        out_c, out_m = run_pair_av(model, mine, ms, vl, al, sigma, txt, mask_full=[vm, am])
        record("apply_model_masks", diff(out_c, out_m))
    # video-only mask: the audio mask key is absent from the payload
    out_c, out_m = run_pair_av(model, mine, ms, vl, al, 0.6, txt, mask_full=[vm, torch.ones_like(am)])
    record("apply_model_video_mask", diff(out_c, out_m))


def test_denoise_mask_values_and_inpaint(av):
    model, mine, ms = av
    vl, al, txt = latents(t=2, h=5, w=7)
    shapes = [vl.shape, al.shape]
    model.latent_shapes = shapes
    vm = torch.ones(1, 8, 2, 5, 7)
    vm[:, :, 0, :3, :2] = 0.2
    vm[:, :, 1, 4:, 5:] = 0.7
    am = torch.ones(1, 6, 2, 5)
    am[..., 3:] = 0.1
    ref = model._denoise_mask_values(cu.pack_latents([vm, am])[0], shapes)
    got = S.denoise_mask_values(vm, am)
    assert ref.keys() == got.keys() == {"denoise_mask", "audio_denoise_mask"}
    for k in ref:
        assert torch.equal(ref[k], got[k]), k
    assert S.denoise_mask_values(torch.ones_like(vm), torch.ones_like(am)) == {}

    # inpaint injection
    packed = cu.pack_latents([vl, S.scale_audio(al, ms.audio_scale)])[0]
    noise = rnd(*packed.shape, seed=5)
    x = rnd(*packed.shape, seed=6)
    mask_packed = cu.pack_latents([vm, am])[0]
    sig = torch.tensor([0.4])
    for with_x in (False, True):
        ref_out = model.scale_latent_inpaint(sig, noise, packed, x=x if with_x else None, denoise_mask=mask_packed if with_x else None)
        mine_out = S.scale_latent_inpaint(
            sig, S.unpack_latents(noise, shapes), S.unpack_latents(packed, shapes),
            S.unpack_latents(x, shapes) if with_x else None, [vm, am] if with_x else None,
            audio_scale=ms.audio_scale, shift=ms.shift, audio_shift=ms.audio_shift)
        record("inpaint_inject", diff(ref_out, S.pack_latents(mine_out)[0]))


def test_apply_model_curve_and_pdd():
    schedule = torch.tensor([1.0, 0.9, 0.6, 0.3, 0.0])
    for extra, kw in (({"adaln_curve_grid": 9}, {}), ({"pdd_steps": 3}, {"schedule": schedule}),
                      ({"pdd_steps": 2, "adaln_curve_grid": 7}, {"schedule": schedule})):
        model, mine, _ = make_comfy_model(extra, seed=2)
        ms = S.ModelSamplingAV()
        vl, al, txt = latents()
        for sigma in (1.0, 0.6, 0.3):
            out_c, out_m = run_pair_av(model, mine, ms, vl, al, sigma, txt, **kw)
            record("apply_model_curve_pdd", diff(out_c, out_m))


def run_pair_image(model, mine, ms, vl, sigma, txt, schedule=None, seed=3, refs=None, tags=None):
    shapes = [vl.shape]
    model.latent_shapes = None
    noise = rnd(*vl.shape, seed=99)
    sig = torch.tensor([sigma], dtype=torch.float32)
    extra_kw = {"minimax_refs": refs} if refs else {}
    if tags is not None:
        extra_kw["minimax_token_tags"] = tags
    conds = model.extra_conds(cross_attn=txt, device=CPU, noise=noise, seed=seed, **extra_kw)
    cross, extra = conds["c_crossattn"].cond, {k: v.cond for k, v in conds.items() if k != "c_crossattn"}
    assert "latent_shapes" not in extra
    lat_in = model.process_latent_in(vl)
    x = model.model_sampling.noise_scaling(sig, noise, lat_in)
    topts = {"sample_sigmas": schedule} if schedule is not None else {}
    out_c = model.process_latent_out(model.apply_model(x, sig, c_crossattn=cross, transformer_options=topts, **extra))

    x_m = ms.noise_scaling(sig, noise, vl)
    payload = dit.make_payload(refs=refs, text_token_tags=tags, seed=seed)
    out = mine(x_m, sigma, mine.preprocess_text_embeds(txt), payload, sample_sigmas=schedule)
    out_m = ms.calculate_denoised(sig, out, x_m)
    return out_c, out_m


@pytest.mark.parametrize("sigma", [1.0, 0.6, 0.0])
def test_apply_model_image(sigma):
    grid = [1.0, 0.7, 0.3, 0.0]
    model, mine, _ = make_comfy_model(image=True, extra={"pdd_sigmas": grid})
    ms = S.ModelSamplingImage(grid)
    assert torch.equal(model.model_sampling.sigmas, ms.sigmas)
    vl, txt = rnd(1, 8, 1, 6, 8, seed=11), rnd(1, 4, 48, seed=13)
    out_c, out_m = run_pair_image(model, mine, ms, vl, sigma, txt)
    record("apply_model_image", diff(out_c, out_m))
    refs = [{"kind": "image", "latent": rnd(1, 8, 1, 4, 6, seed=70), "latent_h": 4, "latent_w": 6}]
    vl = rnd(1, 8, 1, 5, 7, seed=14)  # odd size
    out_c, out_m = run_pair_image(model, mine, ms, vl, sigma, txt, refs=refs, tags=torch.tensor([1, 1, 0, 1]))
    record("apply_model_image_refs", diff(out_c, out_m))


def test_apply_model_image_pdd():
    grid = [1.0, 0.8, 0.4, 0.0]
    model, mine, _ = make_comfy_model(image=True, extra={"pdd_sigmas": grid, "pdd_steps": 3}, seed=4)
    ms = S.ModelSamplingImage(grid)
    vl, txt = rnd(1, 8, 1, 6, 6, seed=11), rnd(1, 4, 48, seed=13)
    schedule = torch.tensor(grid)
    for sigma in (1.0, 0.8, 0.4):
        out_c, out_m = run_pair_image(model, mine, ms, vl, sigma, txt, schedule=schedule)
        record("apply_model_image_pdd", diff(out_c, out_m))


def test_zz_report():
    # run with -s to see the measured maxima
    for name, d in sorted(RESULTS.items()):
        print(f"{name}: {d:.3g}")
    assert all(d <= TOL for d in RESULTS.values())
