"""Parity tests: the torch port in vae.py against ComfyUI's MiniMax H3 VAEs.

Tiny random configs, float32 on CPU, the same random state dict loaded strictly into both.
"""

import sys

import pytest
import torch

COMFY_PATH = "/home/user/v6env/comfyui"
TOL = 1e-5

try:
    if "comfy.cli_args" not in sys.modules:
        sys.path.insert(0, COMFY_PATH)
        sys.argv = [sys.argv[0], "--cpu"]
        import comfy.options
        comfy.options.enable_args_parsing()
    import comfy.ldm.minimax.vae as CV
except Exception as e:  # ComfyUI missing or not importable
    CV = None
    _skip_reason = f"ComfyUI not available: {e}"

pytestmark = pytest.mark.skipif(CV is None, reason="ComfyUI not available")

from v6modules.models.h3 import vae as PV  # noqa: E402

# tiny encoder; the real structure (6 levels, 16x space, 4x time, shortcut convs) is kept
ENC = dict(ch=32, ch_mult=(1, 1, 2, 2, 2, 2), num_res_blocks=2, tile_size=64, tile_overlap_min=32)
DEC = dict(heads=2, dim_head=16)
LAYERS = 2


def randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for key, t in module.state_dict().items():
            if key.endswith("filter"):
                continue
            r = torch.randn(t.shape, generator=g)
            name = key.rsplit(".", 1)[-1]
            if key.endswith("latents_std"):
                v = 0.5 + r.abs()
            elif name in ("scale1", "scale2"):
                v = 0.3 * r
            elif name == "weight" and t.dim() == 1:
                v = 1.0 + 0.1 * r
            elif name == "weight":
                v = r / (t[0].numel() ** 0.5)
            elif name in ("register_tokens", "mask_token", "latents_mean"):
                v = r * 0.5
            else:
                v = 0.1 * r
            t.copy_(v)


def pair(kind, noncausal=False, seed=0):
    if kind == "video":
        c = CV.MiniMaxH3VideoVAE(**ENC, num_layers=LAYERS, decoder=False, noncausal_decoder=noncausal)
        c.post_quant_conv = CV.ops.Conv3d(24, 24, 1)
        cls = CV.NonCausalViT3DDecoder if noncausal else CV.ViT3DDecoder
        c.decoder = cls(patch_size=16, patch_size_t=4, in_channels=24, out_channels=3, num_layers=LAYERS, **DEC)
        m = PV.MiniMaxH3VideoVAE(**ENC, num_layers=LAYERS, noncausal_decoder=noncausal, decoder_kwargs=DEC)
    else:
        if kind == "ph3":
            c = CV.PH3ImageVAE(num_layers=1)
            c.decoder = CV.PH3ImageDecoder(patch_size=16, num_layers=LAYERS, **DEC)
            m = PV.PH3ImageVAE(num_layers=LAYERS, decoder_kwargs=DEC, **ENC)
        else:
            c = CV.MiniMaxH3ImageVAE(num_layers=1)
            c.decoder = CV.ViT3DDecoder(patch_size=16, patch_size_t=1, num_layers=LAYERS, rope_dim_ratio=0.5, rope_dims=2, **DEC)
            m = PV.MiniMaxH3ImageVAE(num_layers=LAYERS, decoder_kwargs=DEC, **ENC)
        c.encoder = CV.EncoderFCN3D(ch_mult=list(ENC["ch_mult"]), space_down=[2, 2, 2, 2, 1, 1], time_down=[1, 2, 2, 1, 1, 1],
                                    in_channels=3, z_channels=24, double_z=True, ch=ENC["ch"], num_res_blocks=ENC["num_res_blocks"])
        c.tile_size, c.tile_overlap_min = ENC["tile_size"], ENC["tile_overlap_min"]
    c.eval()
    randomize(c, seed)
    sd = c.state_dict()
    assert set(sd) == set(m.state_dict())
    assert all(sd[k].shape == v.shape for k, v in m.state_dict().items())
    m.load_state_dict(sd, strict=True)
    return c.eval(), m.eval()


def check(name, a, b):
    assert a.shape == b.shape, (name, a.shape, b.shape)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d = (a - b).abs().max().item()
    print(f"{name}: max abs diff {d:.3g} (out range {a.min().item():.2f}..{a.max().item():.2f})")
    assert d <= TOL, (name, d)


def rand(*shape, seed=1):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).clamp(-1, 1)


@pytest.fixture(scope="module")
def video():
    return pair("video")


@pytest.fixture(scope="module")
def sol():
    return pair("video", noncausal=True, seed=3)


@pytest.fixture(scope="module")
def ph3():
    return pair("ph3", seed=5)


@pytest.fixture(scope="module")
def h3img():
    return pair("h3img", seed=7)


# encode

@pytest.mark.parametrize("frames", [1, 5, 17, 18, 40])
@torch.no_grad()
def test_encode_video(video, frames):
    c, m = video
    x = rand(1, 3, frames, 64, 80, seed=frames)
    check(f"encode T={frames}", c.encode(x), m.encode(x))


@torch.no_grad()
def test_encode_batch_and_4d(video):
    c, m = video
    x = rand(2, 3, 9, 48, 32, seed=11)
    check("encode batch", c.encode(x), m.encode(x))
    x4 = rand(1, 3, 80, 96, seed=12)
    check("encode 4d still", c.encode(x4), m.encode(x4))


@torch.no_grad()
def test_encode_raw_moments_and_tiles(video):
    c, m = video
    x = rand(1, 3, 17, 144, 176, seed=13)  # 4 tile rows / 4 tile cols at tile 64
    xn = c._normalize_pixels(x)
    check("normalize", xn, m._normalize_pixels(x))
    check("tiled_encode 4x4", c.tiled_encode(xn), m.tiled_encode(xn))
    check("encode moments", c._encode_moments(xn[..., :64, :64]), m._encode_moments(xn[..., :64, :64]))
    assert c.split_tiles(144) == m.split_tiles(144)
    for n in (16, 64, 80, 96, 144, 176, 272, 512):
        assert c.split_tiles(n) == m.split_tiles(n)


@torch.no_grad()
def test_encode_tiling_off(video):
    c, m = video
    c.tiling = m.tiling = False
    try:
        x = rand(1, 3, 17, 64, 64, seed=14)
        check("encode no tiling", c.encode(x), m.encode(x))
        z = rand(1, 24, 3, 4, 4, seed=15)
        check("decode no tiling", c.decode(z), m.decode(z))
    finally:
        c.tiling = m.tiling = True


# decode, stock decoder

@pytest.mark.parametrize("t_lat", [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 17])
@torch.no_grad()
def test_decode_temporal(video, t_lat):
    c, m = video
    z = rand(1, 24, t_lat, 5, 6, seed=100 + t_lat)
    shape = c.decode_output_shape(z.shape)
    assert m.decode_output_shape(z.shape) == shape
    ref = c.decode(z)
    out = m.decode(z)
    assert out.shape == shape
    check(f"decode t_lat={t_lat} frames={shape[2]}", ref, out)


@torch.no_grad()
def test_decode_output_shape_all(video, sol):
    for c, m in (video, sol):
        for t in range(1, 41):
            s = (1, 24, t, 3, 4)
            assert c.decode_output_shape(s) == m.decode_output_shape(s), t


@torch.no_grad()
def test_decode_output_buffer(video):
    c, m = video
    z = rand(2, 24, 9, 5, 6, seed=21)
    shape = c.decode_output_shape(z.shape)
    bc = torch.full(shape, float("nan"))
    bm = torch.full(shape, float("nan"))
    rc = c.decode(z, output_buffer=bc)
    rm = m.decode(z, output_buffer=bm)
    assert rm is bm and rc is bc
    assert not torch.isnan(bm).any()  # every frame was written
    check("decode output_buffer", bc, bm)
    check("decode buffer == fresh", bm, m.decode(z))


@torch.no_grad()
def test_decode_chunk_boundaries_have_no_dark_frames(video):
    # the overlap blend must leave boundary frames as bright as their neighbours
    c, m = video
    z = rand(1, 24, 12, 5, 6, seed=22)
    out = m.decode(z)
    per_frame = out.mean(dim=(0, 1, 3, 4))
    ref = c.decode(z).mean(dim=(0, 1, 3, 4))
    assert torch.allclose(per_frame, ref, atol=TOL)
    assert per_frame.min() > 0.5 * per_frame.median()


@torch.no_grad()
def test_decode_tiles(video):
    c, m = video
    z = rand(1, 24, 3, 9, 11, seed=23)  # 144 x 176 px: 4 x 4 tiles at 64
    check("tiled decode 4x4 (clip)", c.decode(z), m.decode(z))
    zl = rand(1, 24, 7, 9, 11, seed=24)
    check("tiled decode 4x4 (temporal)", c.decode(zl), m.decode(zl))
    z1 = rand(1, 24, 1, 9, 11, seed=25)
    check("tiled decode still", c.decode(z1), m.decode(z1))
    zt = rand(1, 24, 3, 9, 11, seed=26)
    check("tiled_decode raw", c.tiled_decode(zt), m.tiled_decode(zt))
    check("tiled_decode frames slice", c.tiled_decode(zt, slice(2, 7)), m.tiled_decode(zt, slice(2, 7)))
    check("decode_tiled api", c.decode_tiled(zt, tile_x=1), m.decode_tiled(zt, tile_x=1))


@torch.no_grad()
def test_still_frame_decoder(video):
    c, m = video
    z = rand(1, 24, 1, 5, 6, seed=27)
    c.still_frame = m.still_frame = 3
    try:
        check("decode still_frame=3", c.decode(z), m.decode(z))
    finally:
        c.still_frame = m.still_frame = None


@torch.no_grad()
def test_decode_raw_decoder(video):
    c, m = video
    z = rand(1, 24, 3, 5, 6, seed=28)
    check("raw decoder", c._decode_pixels(z), m._decode_pixels(z))


# decode, non-causal (Sol) decoder

@pytest.mark.parametrize("t_lat", [1, 2, 4, 5, 6, 8, 10, 11])
@torch.no_grad()
def test_decode_noncausal(sol, t_lat):
    c, m = sol
    z = rand(1, 24, t_lat, 20, 18, seed=200 + t_lat)  # more than one 16x16 window both ways
    ref = c.decode(z)
    out = m.decode(z)
    assert out.shape == c.decode_output_shape(z.shape)
    check(f"noncausal t_lat={t_lat}", ref, out)


@torch.no_grad()
def test_decode_noncausal_buffer_and_batch(sol):
    c, m = sol
    z = rand(2, 24, 7, 17, 19, seed=31)
    shape = c.decode_output_shape(z.shape)
    bm = torch.full(shape, float("nan"))
    m.decode(z, output_buffer=bm)
    assert not torch.isnan(bm).any()
    check("noncausal batch + buffer", c.decode(z), bm)


# image VAEs

@torch.no_grad()
@pytest.mark.parametrize("name", ["ph3", "h3img"])
def test_image_vaes(name, ph3, h3img):
    c, m = {"ph3": ph3, "h3img": h3img}[name]
    x = rand(1, 3, 1, 80, 96, seed=41)
    zc, zm = c.encode(x), m.encode(x)
    check(f"{name} encode", zc, zm)
    for shape in ((1, 24, 1, 5, 6), (2, 24, 1, 9, 11)):
        z = rand(*shape, seed=42)
        check(f"{name} decode {shape}", c.decode(z), m.decode(z))
    check(f"{name} roundtrip", c.decode(zc), m.decode(zm))
    buf_c, buf_m = torch.empty(1, 3, 1, 80, 96), torch.empty(1, 3, 1, 80, 96)
    c.decode(zc, output_buffer=buf_c)
    m.decode(zm, output_buffer=buf_m)
    check(f"{name} decode buffer", buf_c, buf_m)
    with pytest.raises(ValueError):
        m.decode(rand(1, 24, 2, 5, 6))


# state-dict based selection (meta tensors, no weights allocated)

def _meta_sd(keys_shapes):
    return {k: torch.empty(s, device="meta") for k, s in keys_shapes.items()}


def test_selection_from_state_dict():
    with torch.device("meta"):
        stock = _meta_sd({"decoder.transformer_blocks.0.scale1": (2048,), "decoder.transformer_blocks.1.scale1": (2048,),
                          "decoder.transformer_blocks.2.scale1": (2048,), "decoder.proj_out.weight": (3072, 2048),
                          "encoder.conv_in.weight": (128, 3, 3, 3, 3)})
        model, info, sd = PV.create_h3_vae(stock)
        assert type(model) is PV.MiniMaxH3VideoVAE and info.kind == "video"
        assert len(model.decoder.transformer_blocks) == 3 and not model.noncausal and hasattr(model, "encoder")
        assert "latents_mean" in sd and info.latent_channels == 24

        sol = _meta_sd({"blocks.0.scale1": (2048,), "x_embedder.weight": (2048, 24), "proj_out.weight": (3072, 2048)})
        model, info, sd = PV.create_h3_vae(sol)
        assert model.noncausal and info.kind == "sol_video" and "decoder.blocks.0.scale1" in sd
        assert not hasattr(model, "encoder")
        assert info.latent_to_pixel_frames(5) == 17 and info.latent_to_pixel_frames(1) == 1

        ph3 = _meta_sd({"decoder.transformer_blocks.0.scale1": (2048,), "decoder.proj_out.weight": (768, 2048),
                        "decoder.x_embedder.weight": (2048, 24)})
        model, info, _ = PV.create_h3_vae(ph3)
        assert type(model) is PV.PH3ImageVAE and info.not_video

        h3 = _meta_sd({"decoder.transformer_blocks.0.scale1": (1024,), "decoder.proj_out.weight": (768, 1024),
                       "decoder.x_embedder.weight": (1024, 24)})
        model, info, _ = PV.create_h3_vae(h3)
        assert type(model) is PV.MiniMaxH3ImageVAE and info.kind == "h3_image"

        with pytest.raises(NotImplementedError):
            PV.create_h3_vae({**stock, "decoder.proj_out.comfy_quant": torch.empty(1, device="meta")})
    assert PV.is_h3_vae_state_dict(stock) and not PV.is_h3_vae_state_dict({"decoder.conv_in.weight": 0})
    assert info.pixel_to_latent_frames(17 + 5) == 7 and info.pixel_to_latent_frames(1) == 1
