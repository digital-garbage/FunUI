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
    assert sd["blocks.0.norm.weight"].dtype == torch.float32 and sd["blocks.0.mlp.weight"].shape == (6, 64)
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


@pytest.mark.parametrize("kind", ["Q8_0", "Q4_0", "Q5_1"])
def test_quantized_layers_stay_packed_and_give_the_unpacked_answer(tmp_path, kind):
    from backend.quant import GGUFLinear
    from engine.models.h3.server import load_denoiser
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    q = getattr(gguf.GGMLQuantizationType, kind)
    sd = tiny_h3(blocks=2).denoiser.state_dict()
    tensors, linear = {}, 0
    for k, v in sd.items():
        a = v.float().numpy()
        if k.endswith(".weight") and a.ndim == 2 and a.shape[1] % 32 == 0:
            tensors[k] = (gguf.quants.quantize(a, q), q)
            linear += 1
        else:
            tensors[k] = (a, gguf.GGMLQuantizationType.F32)
    path = tmp_path / f"tiny-{kind}.gguf"
    write(path, tensors)
    lazy = load_denoiser(path)
    layers = [m for m in lazy.modules() if isinstance(m, GGUFLinear)]
    assert layers and all(m.weight.dtype == torch.uint8 for m in layers)
    stored = sum(m.weight.numel() for m in layers)
    assert stored < sum(m.in_features * m.out_features for m in layers) * 2          # smaller than bf16
    # a layer answers as a plain Linear on its unpacked weight
    x = torch.randn(1, 5, layers[0].in_features)
    assert torch.allclose(layers[0](x), torch.nn.functional.linear(x, layers[0].dequantized(torch.float32)) + (0 if layers[0].bias is None else layers[0].bias.float()), atol=1e-2)


def test_a_quantized_table_with_no_weight_suffix_is_widened_not_packed(tmp_path):
    g = np.random.default_rng(2)
    quant = gguf.quants.quantize(g.standard_normal((6, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    path = tmp_path / "curve-Q8_0.gguf"
    write(path, {"adaln_basis": (quant, gguf.GGMLQuantizationType.Q8_0), "blocks.0.mlp.weight": (quant, gguf.GGMLQuantizationType.Q8_0)})
    sd = gguf_weights.load(path, packed=True)
    assert sd["adaln_basis"].shape == (6, 64) and sd["adaln_basis"].dtype == torch.bfloat16      # a plain tensor, not bytes with a marker
    assert "adaln_basis.gguf_type" not in sd and "blocks.0.mlp.gguf_type" in sd                     # a layer's weight is still packed


def test_a_tensor_listed_flat_is_given_its_recorded_shape_and_small_float32_stays_float32(tmp_path):
    table = np.arange(8 * 5, dtype=np.float32)
    path = tmp_path / "flat.gguf"
    w = gguf.GGUFWriter(str(path), "minimax_h3")
    w.add_tensor("adaln_t_table", table, raw_dtype=gguf.GGMLQuantizationType.F32)       # flat, as some converters write it
    w.add_array(gguf_weights.SHAPE_KEY + "adaln_t_table", [8, 5])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert weights.header(path)[0]["adaln_t_table"]["shape"] == [8, 5]
    sd = gguf_weights.load(path)
    assert sd["adaln_t_table"].shape == (8, 5) and sd["adaln_t_table"].dtype == torch.float32
    assert torch.equal(sd["adaln_t_table"].flatten(), torch.from_numpy(table))


def test_a_gguf_layer_repacked_to_mxfp8_matches_its_unpacked_weight():
    from backend import quant
    g = np.random.default_rng(3)
    dense = g.standard_normal((64, 128)).astype(np.float32)
    packed = gguf.quants.quantize(dense, gguf.GGMLQuantizationType.Q8_0)
    layer = quant.GGUFLinear(128, 64, False, "Q8_0", packed.shape[1], device="cpu")
    layer.weight = torch.from_numpy(np.ascontiguousarray(packed)).clone()

    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = layer
    holder = Holder()
    done, left = quant.to_mxfp8(holder, ["lin"])
    assert (done, left) == (1, 0) and isinstance(holder.lin, quant.MXFP8Linear)
    want = layer.dequantized(torch.float32)
    got = quant.dequantize_mxfp8(holder.lin.weight, holder.lin.weight_scale)[:64, :128]
    assert torch.allclose(got, want, atol=0.15, rtol=0.1)                 # mxfp8's own rounding on top of Q8_0's


def test_a_merge_made_in_comfyui_loads_although_it_carries_attention_config_tensors(tmp_path):
    from safetensors.torch import save_file
    from engine.models.h3.server import load_denoiser
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    sd = {k: v.contiguous() for k, v in tiny_h3(blocks=2).denoiser.state_dict().items()}
    sd["blocks.0.attn.comfy_attention.config"] = torch.tensor(list(b"{}"), dtype=torch.uint8)
    sd["token_refiner.blocks.0.attn.comfy_attention.config"] = torch.tensor(list(b"{}"), dtype=torch.uint8)
    path = tmp_path / "merge.safetensors"
    save_file(sd, str(path))
    net = load_denoiser(path)
    assert not [k for k in net.state_dict() if "comfy_attention" in k]
