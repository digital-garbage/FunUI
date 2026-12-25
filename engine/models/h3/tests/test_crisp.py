"""Small CPU checks for CrispVAE. No checkpoint files or external runtimes required."""
import json
from types import SimpleNamespace

import pytest
import torch

from backend.quant import Int8RotLinear
from engine.models.h3 import server, stream, vae


def tiny(crisp=True):
    kwargs = dict(heads=2, dim_head=64)
    if crisp:
        kwargs["crisp_config"] = (1, (1, 1, 2, 4), 1)
    model = vae.MiniMaxH3VideoVAE(num_layers=2, encoder=False, noncausal_decoder=True, decoder_kwargs=kwargs)
    rng = torch.Generator().manual_seed(23)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                value.fill_(1)
            else:
                value.normal_(0, .04, generator=rng)
    return model.eval()


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_checkpoint_layout(quantized, combined):
    # The released all-in-one files store a 1x1x1 conv, standalones a matrix.
    with torch.device("meta"):
        sd = {"blocks.0.scale1": torch.empty(2048), "x_embedder.weight": torch.empty(2048, 24),
              "anchor.query": torch.empty(4, 64), "post_quant_conv.weight": torch.empty(24, 24)}
        if combined:
            sd["encoder.conv_in.weight"] = torch.empty(128, 3, 3, 3, 3)
            sd["post_quant_conv.weight"] = torch.empty(24, 24, 1, 1, 1)
        if quantized:
            tag = json.dumps(dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256)).encode()
            sd["blocks.0.attn.to_out.comfy_quant"] = torch.tensor(list(tag), dtype=torch.uint8, device="cpu")
            sd["blocks.0.attn.to_out.weight"] = torch.empty(2048, 2048, dtype=torch.int8)
            sd["blocks.0.attn.to_out.weight_scale"] = torch.empty(2048, 1)
        assert vae.is_h3_vae_state_dict(sd)
        model, info, mapped = vae.create_h3_vae(sd, {"tela.tap_at": "0"})
        assert info.kind == "crisp_video" and hasattr(model, "encoder") == combined
        assert model.decoder.tap_at == 0 and model.decoder.detail.q_blocks[-1].conv.dilation == (4, 4)
        assert mapped["post_quant_conv.weight"].shape == (24, 24, 1, 1, 1)
        assert isinstance(model.decoder.blocks[0].attn.to_out, Int8RotLinear) == quantized
        assert "decoder.anchor.query" in mapped
        assert info.latent_to_pixel_frames(7) == 22
        with pytest.raises(ValueError, match="tap"):
            vae.create_h3_vae(sd, {"tela.tap_at": "3"})


@torch.inference_mode()
def test_crisp_block_state_and_clip_isolation():
    model = tiny()
    z = torch.randn(2, 24, 7, 2, 3, generator=torch.Generator().manual_seed(8))
    expected = model.decode(z)
    assert expected.shape == (2, 3, 22, 32, 48)
    assert expected.isfinite().all() and expected.std() > 0
    model.decoder.detail.frames = 1
    # Pixel frame slices and native blocks share history. Batch members and calls do not.
    torch.testing.assert_close(model.decode(z[1:]), expected[1:], atol=2e-6, rtol=2e-5)
    still = z[:1, :, :1]
    torch.testing.assert_close(model.decode(still), model.decode(still.repeat(1, 1, 5, 1, 1))[:, :, :1])
    with pytest.raises(ValueError, match="Decode-only VAE"):
        model.encode(torch.zeros(1, 3, 1, 32, 48))


@torch.inference_mode()
def test_anchor_pool_ignores_registers_and_taps_change_only_spatial_tokens():
    from engine.models.h3.crisp import inject
    dec = tiny().decoder
    rows = dec._build_geometry(7, 2, 3)["rows"]
    x = torch.randn(rows[-1][1], dec.dim, generator=torch.Generator().manual_seed(31))
    a = dec.anchor(x, rows, dec.num_global, 2, 3)
    for _, end in rows:
        x[end-dec.num_global:end].fill_(88.)
    torch.testing.assert_close(a, dec.anchor(x, rows, dec.num_global, 2, 3))
    for tap in (0, 1):
        before = x.clone()
        inject(dec, x, rows, a, tap)
        for start, end in rows:
            split = end - dec.num_global
            assert not torch.equal(x[start:split], before[start:split])
            assert torch.equal(x[split:end], before[split:end])


@torch.inference_mode()
def test_stream_window_and_separate_decoder(monkeypatch):
    main, replacement = tiny(False), tiny()
    main.compute_dtype = torch.float32
    model = server.H3.__new__(server.H3)
    model.video_vae = main
    info = SimpleNamespace(kind="crisp_video")
    monkeypatch.setattr(server, "load_video_vae", lambda path, dtype: (replacement, info))
    decoder = model.load_video_decoder("test.safetensors")
    assert model.video_vae is main and not hasattr(main.decoder, "detail")
    z = torch.randn(1, 24, 10, 2, 2, generator=torch.Generator().manual_seed(52))
    first, count = stream.window_frames(model, None, z[:, :, :5], decoder)
    second, _ = stream.window_frames(model, z[:, :, :5], z[:, :, 5:], decoder, count)
    assert count == len(first) == len(second) == 17
    torch.testing.assert_close(second, model.decode_video(z, decoder)[17:])


@torch.inference_mode()
def test_detail_keeps_the_same_history_across_uneven_pixel_blocks():
    head = tiny().decoder.detail
    generator = torch.Generator().manual_seed(7)
    tokens = torch.randn(7, 128, generator=generator)
    rgb = torch.randn(1, 3, 28, 16, 16, generator=generator)
    head.frames = 28
    expected = head(tokens, rgb.clone(), 1, 1, 0, {})
    state = {}
    head.frames = 3
    first = head(tokens[:5], rgb[:, :, :20].clone(), 1, 1, 0, state)
    last = head(tokens[5:], rgb[:, :, 20:].clone(), 1, 1, 0, state)
    torch.testing.assert_close(torch.cat((first, last), 2), expected, atol=2e-6, rtol=2e-5)
    assert len(state) == 7 and all(len(frames) == 2 for frames in state.values())
    assert not torch.equal(last, head(tokens[5:], rgb[:, :, 20:].clone(), 1, 1, 0, {}))
