"""A .gguf denoiser file reads as an ordinary state dict, widened at load."""

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")

from backend import gguf_weights, model_files, weights


def write(path, tensors):
    w = gguf.GGUFWriter(str(path), "minimax_h3")
    for name, (arr, kind) in tensors.items():
        w.add_tensor(name, arr, raw_dtype=kind)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make(tmp_path):
    g = np.random.default_rng(1)
    full = g.standard_normal((4, 64)).astype(np.float32)
    quant = gguf.quants.quantize(g.standard_normal((6, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    path = tmp_path / "tiny-Q8_0.gguf"
    write(path, {"model.diffusion_model.blocks.0.norm.weight": (full, gguf.GGMLQuantizationType.F32),
                 "blocks.0.mlp.weight": (quant, gguf.GGMLQuantizationType.Q8_0)})
    return path, full


def test_header_load_and_mapped_agree_and_strip_the_converter_prefix(tmp_path):
    path, full = make(tmp_path)
    assert gguf_weights.is_gguf(path)
    tensors, meta = weights.header(path)
    assert tensors["blocks.0.norm.weight"]["shape"] == [4, 64] and tensors["blocks.0.mlp.weight"]["shape"] == [6, 64]
    sd = weights.mapped(path)
    assert set(sd) == {"blocks.0.norm.weight", "blocks.0.mlp.weight"}
    assert sd["blocks.0.norm.weight"].dtype == torch.bfloat16 and sd["blocks.0.mlp.weight"].shape == (6, 64)
    assert torch.allclose(sd["blocks.0.norm.weight"].float(), torch.from_numpy(full), atol=0.05)
    only = weights.load(path, "blocks.0.", keys=["mlp.weight"], dtype=torch.float32)
    assert list(only) == ["mlp.weight"] and only["mlp.weight"].dtype == torch.float32


def test_a_damaged_file_is_refused_in_plain_words(tmp_path):
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"GGUF" + b"\x00" * 8)
    with pytest.raises(weights.WeightsError, match="bad.gguf"):
        weights.header(path)


def test_a_gguf_denoiser_loads_as_the_model(tmp_path):
    from engine.models.h3.server import load_denoiser
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    sd = tiny_h3(blocks=2).denoiser.state_dict()
    path = tmp_path / "tiny.gguf"
    write(path, {k: (v.float().numpy(), gguf.GGMLQuantizationType.F32) for k, v in sd.items()})
    net = load_denoiser(path)
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in tiny_h3(blocks=2).denoiser.parameters())
