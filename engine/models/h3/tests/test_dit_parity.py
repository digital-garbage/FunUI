"""The H3 DiT in dit.py against ComfyUI's comfy/ldm/minimax/model.py, same random weights, float32 CPU."""

import json
import math
import types

import pytest
import torch

from .ref import (TOL, TINY, build_pair, call_ref, call_ref_image, comfy, dit, maxdiff, rnd)  # noqa: F401 (comfy: ref init)

SIGMAS = [1.0, 0.8, 0.35, 0.02, 1e-3]
RESULTS = {}


def record(name, d):
    RESULTS[name] = max(d, RESULTS.get(name, 0.0))
    assert d <= TOL, f"{name}: max abs diff {d}"


def inputs(t=3, h=6, w=6, a=5, c=8, ca=6, text_len=4, text_dim=48, seed=1):
    return (rnd(1, c, t, h, w, seed=seed), rnd(1, ca, 2, a, seed=seed + 1), rnd(1, text_len, text_dim, seed=seed + 2))


def run_av(ref, mine, sigma, v, a, txt, payload=None, **kw):
    ro = call_ref(ref, v, a, sigma, txt, payload, **kw)
    mo = mine(v, a, sigma, txt, payload, **kw)
    return maxdiff(ro, mo)


def sd_shapes(m):
    return {k: tuple(t.shape) for k, t in m.state_dict().items()}


@pytest.fixture(scope="module")
def av():
    return build_pair()


@pytest.fixture(scope="module")
def img():
    return build_pair(image=True)


def test_state_dict_keys_identical(av, img):
    for ref, mine, _ in (av, img):
        assert list(ref.state_dict().keys()) == list(mine.state_dict().keys())
        assert sd_shapes(ref) == sd_shapes(mine)


@pytest.mark.parametrize("sigma", SIGMAS)
def test_t2av(av, sigma):
    ref, mine, _ = av
    v, a, txt = inputs()
    record("t2av", run_av(ref, mine, sigma, v, a, txt))


@pytest.mark.parametrize("shape", [(1, 6, 6), (2, 5, 7), (5, 8, 4), (9, 4, 4), (1, 1, 1)])
def test_odd_sizes(av, shape):
    # includes frame counts off the 1+4k pixel grid, odd latent h/w (circular padding) and a single latent frame
    ref, mine, _ = av
    t, h, w = shape
    v, a, txt = inputs(t=t, h=h, w=w)
    record("odd_sizes", run_av(ref, mine, 0.6, v, a, txt))


def test_audio_scale_carry(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    for sigma in SIGMAS:
        payload = {"audio_scale": 12.0 / 3.0}
        record("audio_scale", run_av(ref, mine, sigma, v, a, txt, payload))


def test_shift_overrides(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    ro = call_ref(ref, v, a, 0.5, txt, {"audio_scale": 2.0},
                  transformer_options={"minimax_h3_sigma_shift_video": 6.0, "minimax_h3_sigma_shift_audio": 3.0})
    mo = mine(v, a, 0.5, txt, {"audio_scale": 2.0}, sigma_shift_video=6.0, sigma_shift_audio=3.0)
    record("shift_overrides", maxdiff(ro, mo))


def test_prerefined_text(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    pre_ref = ref.preprocess_text_embeds(txt)
    pre_mine = mine.preprocess_text_embeds(txt)
    record("preprocess_text", float((pre_ref - pre_mine).abs().max()))
    record("prerefined_text", maxdiff(call_ref(ref, v, a, 0.4, pre_ref), mine(v, a, 0.4, pre_mine)))


def test_text_token_tags(av):
    ref, mine, _ = av
    v, a, txt = inputs(text_len=6)
    tags = torch.tensor([1, 1, 0, 0, 0, 1])
    record("text_tags", run_av(ref, mine, 0.5, v, a, txt, dit.make_payload(text_token_tags=tags)))


def test_keyframes(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    kfs = [{"resolved_frame_index": 0, "latent": rnd(1, 8, 2, 6, 6, seed=10), "audio_latent": rnd(1, 6, 2, 3, seed=11)},
           {"resolved_frame_index": 5, "latent": rnd(1, 8, 1, 6, 6, seed=12)},
           {"resolved_frame_index": 2, "audio_latent": rnd(1, 6, 2, 2, seed=13)}]
    for sigma in (1.0, 0.5, 0.01):
        payload = dit.make_payload(keyframes=kfs, seed=7)
        record("keyframes", run_av(ref, mine, sigma, v, a, txt, payload))
    # no condition noise (aug 1.0 keeps the latents) and a different aug value
    record("keyframes_aug", run_av(ref, mine, 0.5, v, a, txt,
                                   dit.make_payload(keyframes=kfs, seed=3, visual_cond_noise_aug=0.9, audio_cond_noise_aug=0.95)))


def test_refs(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    refs = [{"kind": "image", "latent": rnd(1, 8, 1, 6, 6, seed=20), "latent_h": 6, "latent_w": 6},
            {"kind": "audio", "audio_latent": rnd(1, 6, 2, 4, seed=21), "ref_audio_t": 4},
            {"kind": "video_audio", "latent": rnd(1, 8, 2, 4, 6, seed=22), "audio_latent": rnd(1, 6, 2, 5, seed=23),
             "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 5},
            {"kind": "video", "latent": rnd(1, 8, 2, 6, 6, seed=24), "latent_t": 2, "latent_h": 6, "latent_w": 6, "ref_audio_t": 0}]
    for sigma in (1.0, 0.45, 0.01):
        record("refs", run_av(ref, mine, sigma, v, a, txt, dit.make_payload(refs=refs, seed=5)))


def test_keyframes_and_refs(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    kfs = [{"resolved_frame_index": 3, "latent": rnd(1, 8, 1, 6, 6, seed=30), "audio_latent": rnd(1, 6, 2, 2, seed=31)}]
    refs = [{"kind": "image", "latent": rnd(1, 8, 1, 6, 6, seed=32), "latent_h": 6, "latent_w": 6}]
    record("keyframes_refs", run_av(ref, mine, 0.7, v, a, txt, dit.make_payload(keyframes=kfs, refs=refs)))


def test_prebuilt_layout(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    layout = dit.PackedLayout(4, 3, 6, 6, 5)
    layout_ref = comfy.ldm.minimax.model.PackedLayout(4, 3, 6, 6, 5)
    assert torch.equal(layout.position_ids, layout_ref.position_ids)
    assert layout.segments == layout_ref.segments
    ro = call_ref(ref, v, a, 0.5, txt, {"layout": layout_ref})
    mo = mine(v, a, 0.5, txt, {"layout": layout})
    record("prebuilt_layout", maxdiff(ro, mo))


def _layout_equal(mine, ref):
    assert mine.seq_len == ref.seq_len
    assert mine.segments == ref.segments
    assert mine.signature == ref.signature
    for name in ("position_ids", "img_pos", "img_update", "audio_pos", "audio_update"):
        assert torch.equal(getattr(mine, name), getattr(ref, name)), name


def test_layouts_equal():
    kfs = [{"resolved_frame_index": 4, "latent": rnd(1, 8, 2, 6, 6), "audio_latent": rnd(1, 6, 2, 3)}]
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 8},
            {"kind": "video_audio", "latent_t": 7, "latent_h": 4, "latent_w": 6, "ref_audio_t": 9},
            {"kind": "audio", "ref_audio_t": 3}]
    for args in ((4, 3, 6, 6, 5), (0, 1, 2, 2, 1), (7, 6, 10, 12, 20)):
        for extra in ({}, {"keyframes": kfs}, {"refs": refs}, {"keyframes": kfs, "refs": refs}):
            _layout_equal(dit.PackedLayout(*args, **extra), comfy.ldm.minimax.model.PackedLayout(*args, **extra))


def test_masks(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    # video: first frame preserved, second half-strength in one corner; audio: first half preserved
    vm = torch.ones(1, 1, 3, 6, 6)
    vm[:, :, 0] = 0.0
    vm[:, :, 1, :2, :2] = 0.5
    am = torch.ones(1, 1, 2, 5)
    am[..., :2] = 0.0
    for sigma in (1.0, 0.6, 0.02):
        record("mask_video", run_av(ref, mine, sigma, v, a, txt, None, denoise_mask=vm))
        record("mask_audio", run_av(ref, mine, sigma, v, a, txt, None, audio_denoise_mask=am))
        record("mask_both", run_av(ref, mine, sigma, v, a, txt, {"audio_scale": 4.0}, denoise_mask=vm, audio_denoise_mask=am))
    # a mask that is uniform and below 1 collapses to one timestep per stream
    uni = torch.full((1, 1, 3, 6, 6), 0.5)
    record("mask_uniform", run_av(ref, mine, 0.6, v, a, txt, None, denoise_mask=uni, audio_denoise_mask=torch.full((1, 1, 2, 5), 0.25)))
    # an all-ones mask is the unmasked path
    record("mask_ones", run_av(ref, mine, 0.6, v, a, txt, None, denoise_mask=torch.ones(1, 1, 3, 6, 6)))


def test_masks_with_conditioning_and_odd_size(av):
    ref, mine, _ = av
    v, a, txt = inputs(t=2, h=5, w=7)
    vm = torch.ones(1, 1, 2, 5, 7)
    vm[:, :, 0, :3] = 0.0
    kfs = [{"resolved_frame_index": 0, "latent": rnd(1, 8, 1, 6, 8, seed=40)}]
    record("mask_odd_cond", run_av(ref, mine, 0.5, v, a, txt, dit.make_payload(keyframes=kfs), denoise_mask=vm))


def test_curve_adaln():
    ref, mine, cfg = build_pair(adaln_curve_grid=9, seed=3)
    assert "adaln_t_table" in mine.state_dict() and "time_embedder.proj_in.weight" not in mine.state_dict()
    v, a, txt = inputs()
    for sigma in SIGMAS + [0.0]:
        record("curve", run_av(ref, mine, sigma, v, a, txt, {"audio_scale": 4.0}))
    vm = torch.ones(1, 1, 3, 6, 6)
    vm[:, :, 0] = 0.3
    record("curve_mask", run_av(ref, mine, 0.5, v, a, txt, None, denoise_mask=vm))


def test_gate_compress_loads():
    ref, mine, _ = build_pair(gate_compress=True, seed=4)
    assert mine.blocks[0].attn.to_gate_compress is not None
    assert list(ref.state_dict().keys()) == list(mine.state_dict().keys())
    v, a, txt = inputs()
    record("gate_compress", run_av(ref, mine, 0.5, v, a, txt))


@pytest.mark.parametrize("n", [2, 3])
def test_pdd_video(n):
    ref, mine, _ = build_pair(pdd_steps=n, seed=5)
    assert mine.final_layer.pdd_steps == n
    v, a, txt = inputs()
    schedule = torch.tensor([1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0])
    for sigma in (1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.45):
        ro = call_ref(ref, v, a, sigma, txt, None, transformer_options={"sample_sigmas": schedule})
        mo = mine(v, a, sigma, txt, None, sample_sigmas=schedule)
        record(f"pdd_video_{n}", maxdiff(ro, mo))
    # the last schedule point steps to itself
    ro = call_ref(ref, v, a, 0.0, txt, None, transformer_options={"sample_sigmas": schedule})
    record(f"pdd_video_{n}_last", maxdiff(ro, mine(v, a, 0.0, txt, None, sample_sigmas=schedule)))
    with pytest.raises(ValueError):
        mine(v, a, 0.5, txt)


def test_pdd_with_curve_and_shifts():
    ref, mine, _ = build_pair(pdd_steps=3, adaln_curve_grid=7, seed=6)
    v, a, txt = inputs()
    schedule = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0])
    ro = call_ref(ref, v, a, 0.5, txt, {"audio_scale": 3.0}, transformer_options={
        "sample_sigmas": schedule, "minimax_h3_sigma_shift_video": 8.0, "minimax_h3_sigma_shift_audio": 2.0})
    mo = mine(v, a, 0.5, txt, {"audio_scale": 3.0}, sample_sigmas=schedule, sigma_shift_video=8.0, sigma_shift_audio=2.0)
    record("pdd_curve_shift", maxdiff(ro, mo))


# image model

@pytest.mark.parametrize("sigma", SIGMAS + [0.0])
def test_image(img, sigma):
    ref, mine, _ = img
    v = rnd(1, 8, 1, 6, 8)
    txt = rnd(1, 4, 48, seed=3)
    ro = call_ref_image(ref, v, sigma, txt)
    record("image", float((ro - mine(v, sigma, txt)).abs().max()))


def test_image_odd_size_and_refs(img):
    ref, mine, _ = img
    v = rnd(1, 8, 1, 5, 7)
    txt = rnd(1, 4, 48, seed=3)
    refs = [{"kind": "image", "latent": rnd(1, 8, 1, 6, 8, seed=50), "latent_h": 6, "latent_w": 8},
            {"kind": "image", "latent": rnd(1, 8, 1, 4, 4, seed=51), "latent_h": 4, "latent_w": 4}]
    payload = dit.make_payload(refs=refs, seed=9, text_token_tags=torch.tensor([1, 0, 0, 1]))
    for sigma in (1.0, 0.5, 0.01):
        ro = call_ref_image(ref, v, sigma, txt, payload)
        record("image_refs", float((ro - mine(v, sigma, txt, payload)).abs().max()))


def test_image_pdd():
    sig = [1.0, 0.75, 0.4, 0.0]
    ref, mine, _ = build_pair(image=True, pdd_steps=3, pdd_sigmas=sig, seed=8)
    v = rnd(1, 8, 1, 6, 6)
    txt = rnd(1, 4, 48, seed=3)
    schedule = torch.tensor(sig)
    for sigma in (1.0, 0.75, 0.4, 0.55):
        ro = call_ref_image(ref, v, sigma, txt, None, transformer_options={"sample_sigmas": schedule})
        record("image_pdd", float((ro - mine(v, sigma, txt, None, sample_sigmas=schedule)).abs().max()))
    # a non-PDD style schedule (not on the grid) picks the nearest points
    sched = torch.tensor([0.95, 0.6, 0.2, 0.0])
    ro = call_ref_image(ref, v, 0.6, txt, None, transformer_options={"sample_sigmas": sched})
    record("image_pdd_offgrid", float((ro - mine(v, 0.6, txt, None, sample_sigmas=sched)).abs().max()))


def test_image_curve():
    ref, mine, _ = build_pair(image=True, adaln_curve_grid=6, seed=9)
    v = rnd(1, 8, 1, 6, 6)
    txt = rnd(1, 4, 48, seed=3)
    record("image_curve", float((call_ref_image(ref, v, 0.3, txt) - mine(v, 0.3, txt)).abs().max()))


# hooks

def test_hooks_do_not_change_result(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    base = mine(v, a, 0.5, txt)
    calls = []

    def spy(i, x, inner):
        calls.append(i)
        return inner(x)

    def twice(i, x, inner):
        inner(x)           # calling inner more than once must not corrupt x
        return inner(x)

    out = mine(v, a, 0.5, txt, block=[spy, twice, spy])
    assert calls == [0, 0, 0, 1, 1, 1]
    assert maxdiff(base, out) == 0.0
    record("block_hooks_vs_comfy", maxdiff(call_ref(ref, v, a, 0.5, txt), out))


def test_hook_order_and_modification(av):
    _, mine, _ = av
    v, a, txt = inputs()
    order = []

    def outer(i, x, inner):
        order.append(("outer", i))
        return inner(x)

    def innerhook(i, x, inner):
        order.append(("inner", i))
        return inner(x)

    mine(v, a, 0.5, txt, block=[outer, innerhook])
    assert order[:2] == [("outer", 0), ("inner", 0)]
    # a hook can change the stream
    changed = mine(v, a, 0.5, txt, block=[lambda i, x, inner: inner(x) + 0.5 if i == 1 else inner(x)])
    assert maxdiff(changed, mine(v, a, 0.5, txt)) > 1e-4


def test_attend_hook(av):
    ref, mine, _ = av
    v, a, txt = inputs()
    seen = []

    def attend(q, k, v_, info):
        seen.append((tuple(q.shape), info["block_index"], info["heads"], info["head_dim"], info["attn"] is not None))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v_)

    out = mine(v, a, 0.5, txt, attend=attend)
    seq = dit.PackedLayout(4, 3, 6, 6, 5).seq_len
    assert seen == [((1, 2, seq, 32), 0, 2, 32, True), ((1, 2, seq, 32), 1, 2, 32, True)]
    record("attend_hook", maxdiff(call_ref(ref, v, a, 0.5, txt), out))

    # a different kernel gives a different result
    out2 = mine(v, a, 0.5, txt, attend=lambda q, k, v_, info: torch.zeros_like(q))
    assert maxdiff(out2, out) > 1e-3


# config detection

def _detect(sd, metadata=None):
    return comfy.model_detection.detect_unet_config(sd, "", metadata)


def _normalized(cfg):
    cfg = dict(cfg)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}


@pytest.mark.parametrize("kind", ["av", "image", "curve", "pdd", "gate", "image_pdd"])
def test_config_from_state_dict(kind):
    over, image, meta = {}, False, None
    if kind == "curve":
        over = {"adaln_curve_grid": 9}
    elif kind == "pdd":
        over = {"pdd_steps": 3}
        meta = {"config": json.dumps({"transformer": {"pdd_steps": 3}})}
    elif kind == "gate":
        over = {"gate_compress": True}
    elif kind == "image":
        image = True
    elif kind == "image_pdd":
        image, over = True, {"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5, 0.0]}
        meta = {"config": json.dumps({"transformer": {"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5, 0.0]}})}
    ref, mine, cfg = build_pair(image=image, **over)
    sd = ref.state_dict()
    expected = _detect(sd, meta)
    got = dit.config_from_state_dict(sd, meta)
    assert _normalized(got) == _normalized(expected)
    # from shapes only
    assert dit.config_from_state_dict({k: tuple(v.shape) for k, v in sd.items()}, meta) == got
    # and the detected config rebuilds a model the state dict loads into
    kw = {k: v for k, v in got.items() if k != "image_model"}
    if image:
        kw.setdefault("pdd_sigmas", [1.0, 0.0])  # image checkpoints carry pdd_sigmas in their metadata
    cls = dit.MiniMaxH3ImageModel if image else dit.MiniMaxH3Model
    cls(**kw).load_state_dict(sd, strict=True)
    # the key prefix variant
    prefixed = {"model.diffusion_model." + k: v for k, v in sd.items()}
    assert dit.config_from_state_dict(prefixed, meta, "model.diffusion_model.") == got


def test_config_none_for_other_models():
    assert dit.config_from_state_dict({"foo.weight": (1, 2)}) is None


def test_zz_report():
    # run with -s to see the measured maxima
    for name, d in sorted(RESULTS.items()):
        print(f"{name}: {d:.3g}")
    assert all(d <= TOL for d in RESULTS.values())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bf16_file_loads_and_runs(dtype):
    """A bf16 checkpoint (as shipped) loaded the server's way: big weights stay bf16 and are cast at use,
    small buffers (curve table, rope) take the model's own dtypes. On a GPU the model runs in bf16."""
    from ..server import _cast_and_load
    ref, _mine, cfg = build_pair(adaln_curve_grid=7, seed=6)
    sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in ref.state_dict().items()}
    with torch.device("meta"):
        model = dit.MiniMaxH3Model(**cfg, dtype=dtype)
    model = _cast_and_load(model, sd, keep_stored=(torch.bfloat16, torch.float16))
    assert model.adaln_t_table.dtype == torch.float32
    v, a, txt = inputs()
    out = model(v.to(dtype), a.to(dtype), 0.6, txt.to(dtype), {"audio_scale": 4.0})
    ro = call_ref(ref, v, a, 0.6, txt, {"audio_scale": 4.0})
    for o, r in zip(out, ro):
        assert o.dtype == dtype and torch.isfinite(o).all()
        assert (o.float() - r).abs().max() < 0.1 * r.abs().max() + 0.05
