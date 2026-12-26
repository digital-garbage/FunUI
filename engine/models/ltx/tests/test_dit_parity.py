"""The LTX denoiser in dit.py against ComfyUI's comfy/ldm/lightricks, same random weights, float32 CPU."""

import json

import pytest
import torch

from .ref import LTX23, av, build_pair, comfy, dit, rnd  # noqa: F401

TOL = 2e-5
FRAMES, H, W, A = 3, 4, 2, 5


def inputs(cfg, frames=FRAMES, audio=A, text=6):
    width = cfg["cross_attention_dim"] + cfg["audio_cross_attention_dim"] if not cfg.get("caption_projection_first_linear", True) else cfg["caption_channels"]
    return rnd(1, cfg["in_channels"], frames, H, W), rnd(1, 8, audio, 16, seed=2), rnd(1, text, width, seed=3)


def call_ref(ref, video, audio, sigma, context, frame_rate=24.0, denoise_mask=None, audio_denoise_mask=None):
    """The way ComfyUI's LTXAV base model calls it: a start picture turns the two timesteps into per-token ones."""
    t = torch.tensor([sigma])
    v_t = a_t = t
    if denoise_mask is not None:
        v_t = ref.patchifier.patchify((denoise_mask * t.view(1, 1, 1, 1, 1))[:, :1])[0]
    if audio_denoise_mask is not None:
        a_t = ref.a_patchifier.patchify((audio_denoise_mask * t.view(1, 1, 1, 1))[:, :1, :, :1])[0]
    return ref.forward([video.clone(), audio.clone()], (v_t, a_t), context.clone(), attention_mask=None, frame_rate=frame_rate,
                       transformer_options={}, denoise_mask=denoise_mask)


def compare(ref, mine, video, audio, sigma, raw, **kw):
    ref_context = ref.preprocess_text_embeds(raw.clone(), unprocessed=True)
    context = mine.preprocess_text_embeds(raw)
    assert (context - ref_context).abs().max() <= TOL
    want = call_ref(ref, video, audio, sigma, ref_context, **kw)
    got = mine(video, audio, sigma, context, **kw)
    for name, g, w in zip(("video", "audio"), got, want):
        assert g.shape == w.shape
        assert (g - w).abs().max() <= TOL * max(1.0, float(w.abs().max())), name


@pytest.fixture(scope="module", params=["own_text_projection", "ltx23"])
def pair(request):
    return build_pair(**(LTX23 if request.param == "ltx23" else {}))


def test_same_weight_names(pair):
    ref, mine, _ = pair
    assert {k: tuple(v.shape) for k, v in ref.state_dict().items()} == {k: tuple(v.shape) for k, v in mine.state_dict().items()}


@pytest.mark.parametrize("sigma", [1.0, 0.7, 0.02])
def test_text_to_video(pair, sigma):
    ref, mine, cfg = pair
    video, audio, raw = inputs(cfg)
    compare(ref, mine, video, audio, sigma, raw)


def one_level_between_the_streams(ref, monkeypatch):
    # ComfyUI gives each token its own level here. LTX's own pipelines give all tokens the other stream's level, and so does FunUI.
    for name in ("av_ca_audio_scale_shift_adaln_single", "av_ca_video_scale_shift_adaln_single"):
        layer = getattr(ref, name)
        monkeypatch.setattr(layer, "forward", lambda t, *a, inner=layer.forward, **kw: inner(t.max().expand_as(t), *a, **kw))


@pytest.mark.parametrize("strength", [1.0, 0.6])
def test_pictures_pinned_along_the_way(pair, monkeypatch, strength):
    from comfy_extras.nodes_lt import LTXVAddGuide
    ref, mine, cfg = pair
    one_level_between_the_streams(ref, monkeypatch)
    video, audio, raw = inputs(cfg)
    context = mine.preprocess_text_embeds(raw)
    pictures, at, sigma = [rnd(1, cfg["in_channels"], 1, H, W, seed=s) for s in (11, 12)], [5, 8 * (FRAMES - 1)], 0.8
    cond = [[torch.zeros(1), {}]]
    for z, frame in zip(pictures, at):
        cond = LTXVAddGuide.add_keyframe_index(cond, frame, z, (8, 32, 32))
    mask = torch.ones(1, 1, FRAMES + 2, H, W)
    mask[:, :, 0] = 0.0                                             # a start picture too
    mask[:, :, FRAMES:] = 1 - strength
    levels = ref.patchifier.patchify(mask * sigma)[0]
    want = ref.forward([torch.cat((video, *pictures), dim=2), audio.clone()], (levels, torch.tensor([sigma])), context.clone(), attention_mask=None,
                       frame_rate=24.0, transformer_options={}, denoise_mask=mask, keyframe_idxs=cond[0][1]["keyframe_idxs"])
    got = mine(video, audio, sigma, context, denoise_mask=mask[:, :, :FRAMES], guides=[(z, f, 1 - strength) for z, f in zip(pictures, at)])
    assert got[0].shape == video.shape
    assert (got[0] - want[0][:, :, :FRAMES]).abs().max() <= TOL * float(want[0].abs().max())
    assert (got[1] - want[1]).abs().max() <= TOL * float(want[1].abs().max())
    plain = mine(video, audio, sigma, context, denoise_mask=mask[:, :, :FRAMES])
    assert not torch.allclose(got[0], plain[0]) and not torch.allclose(got[1], plain[1])


def test_start_picture_and_kept_sound(pair, monkeypatch):
    ref, mine, cfg = pair
    one_level_between_the_streams(ref, monkeypatch)
    video, audio, raw = inputs(cfg)
    mask = torch.ones(1, 1, FRAMES, H, W)
    mask[:, :, 0] = 0.0
    mask[:, :, 1, 0] = 0.5                      # part of a frame, so tokens of one frame differ
    heard = torch.ones(1, 1, A, 1)
    heard[:, :, :2] = 0.0
    compare(ref, mine, video, audio, 0.8, raw, denoise_mask=mask)
    compare(ref, mine, video, audio, 0.8, raw, denoise_mask=mask, audio_denoise_mask=heard, frame_rate=30.0)


def test_long_text_and_one_frame(pair):
    ref, mine, cfg = pair
    video, audio, raw = inputs(cfg, frames=1, audio=1, text=130)
    compare(ref, mine, video, audio, 0.5, raw)


def test_keyframe_marker():
    ref, mine, cfg = build_pair(**dict(LTX23, use_keyframes_abs_pos_embedding=True))
    video, audio, raw = inputs(cfg)
    compare(ref, mine, video, audio, 0.6, raw)


def test_hooks_wrap_blocks_in_order_and_may_run_one_twice(pair):
    _, mine, cfg = pair
    video, audio, raw = inputs(cfg)
    context = mine.preprocess_text_embeds(raw)
    plain = mine(video, audio, 0.7, context)
    seen = []

    def outer(i, x, inner):
        seen.append(("outer", i))
        inner(x)                                  # an extra pass must not change what the block is given
        return inner(x)

    def inner_hook(i, x, inner):
        seen.append(("inner", i))
        return inner(x)

    hooked = mine(video, audio, 0.7, context, block=[outer, inner_hook])
    assert seen == [("outer", 0), ("inner", 0), ("inner", 0), ("outer", 1), ("inner", 1), ("inner", 1)]
    assert all(torch.equal(a, b) for a, b in zip(plain, hooked))


def test_attend_sees_every_attention(pair):
    _, mine, cfg = pair
    video, audio, raw = inputs(cfg)
    kinds = []

    def attend(q, k, v, info):
        kinds.append((info["block_index"], info["kind"]))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    mine(video, audio, 0.7, mine.preprocess_text_embeds(raw), attend=attend)
    assert [k for i, k in kinds if i == 0] == ["video_self", "video_text", "audio_self", "audio_text", "audio_to_video", "video_to_audio"]


def test_settings_are_read_from_the_file(pair):
    ref, _, cfg = pair
    state = ref.state_dict()
    header = {"config": json.dumps({"transformer": {k: v for k, v in cfg.items() if k != "num_layers"}})}
    found = dit.config_from_state_dict({k: tuple(v.shape) for k, v in state.items()}, header)
    assert found["num_layers"] == 2 and found["use_keyframes_abs_pos_embedding"] is False
    dit.LTXAVModel(**found).load_state_dict(state, strict=True)
    assert dit.config_from_state_dict({"foo.weight": (1,)}) is None


def test_weights_stored_in_bf16_run_at_the_latents_type(pair):
    _, mine, cfg = pair
    stored = dit.LTXAVModel(**cfg)
    stored.load_state_dict({k: v.to(torch.bfloat16) for k, v in mine.state_dict().items()}, assign=True)
    video, audio, raw = inputs(cfg)
    out = stored.requires_grad_(False)(video, audio, 0.6, stored.preprocess_text_embeds(raw), denoise_mask=torch.ones(1, 1, FRAMES, H, W))
    assert all(o.dtype == torch.float32 and torch.isfinite(o).all() for o in out)
