"""Weights stored in 3 to 6 bits a value (W3A8 to W6A8 files): read, unpacked to int8, folded with changes, and run while still packed."""
import json

import pytest
import torch
from torch import nn

from backend import quant
from backend.quant import Int8RotLinear, PackedInt8Linear, install_quantized

NAMES = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}


def pack(codes, bits):
    """The bit planes of a row, written out slowly."""
    planes = {3: ((2, 0), (1, 2)), 4: ((4, 0),), 5: ((4, 0), (1, 4)), 6: ((4, 0), (2, 4))}[bits]
    rows = []
    for width, shift in planes:
        each = 8 // width
        part = (codes >> shift) & ((1 << width) - 1)
        rows.append(sum(part[:, j::each] << (width * j) for j in range(each)))
    return torch.cat(rows, 1).to(torch.uint8).view(torch.int8)


def fixture(bits, group=16, cols=256, rows=5, correction=False):
    g = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 1 << bits, (rows, cols), generator=g)
    rel = (torch.rand(rows, cols // group, generator=g) * 6 + 0.5).to(torch.float8_e4m3fn)
    channel = torch.arange(1., rows + 1) / 100
    book = torch.sort(torch.randn(1 << bits, generator=g) * 20).values if bits in (3, 4) else None
    levels = book if book is not None else torch.arange(1 << bits) - float(1 << (bits - 1))
    want = (levels[codes] * rel.float().repeat_interleave(group, 1)).round().clamp(-127, 127).to(torch.int8)
    tag = {"format": NAMES[bits], "group_size": group, "convrot": True, "convrot_groupsize": 256}
    state = {"0.weight": pack(codes, bits), "0.weight_s_rel": rel, "0.weight_s_channel": channel, "0.bias": torch.arange(float(rows)),
             "0.comfy_quant": torch.tensor(list(json.dumps(tag).encode()), dtype=torch.uint8)}
    if book is not None:
        state["0.weight_codebook"] = book
    if correction:
        state["0.weight_correction"] = torch.randn(cols // group, rows, generator=g) * 0.1
    return state, want


def layer_of(state, cols=256, rows=5):
    model = nn.Sequential(nn.Linear(cols, rows, device="meta"))
    model.load_state_dict(install_quantized(model, state), strict=True, assign=True)
    return model


def plain(weight, scale, bias, group=256):
    ref = Int8RotLinear(weight.shape[1], weight.shape[0], True, group)
    ref.load_state_dict(dict(weight=weight, weight_scale=scale, bias=bias))
    return ref


@pytest.mark.parametrize("bits,group", [(3, 16), (4, 4), (4, 16), (4, 32), (5, 16), (6, 16), (6, 32)])
def test_a_packed_layer_answers_as_int8_while_packed_and_after_it_is_unpacked(bits, group):
    state, want = fixture(bits, group)
    model = layer_of(state)
    layer = model[0]
    assert isinstance(layer, PackedInt8Linear) and layer.weight.shape == (5, 256 * bits // 8)
    assert torch.equal(layer.weight, state["0.weight"]), "the weight stays the file's own bytes"
    ref = plain(want, state["0.weight_s_channel"][:, None], state["0.bias"])
    x = torch.randn(2, 3, 256)
    assert torch.equal(model(x), ref(x))
    gate = torch.randn(3, 512)
    assert torch.equal(layer.forward_swiglu(gate), ref.forward_swiglu(gate))
    layer.become((), None)
    assert type(layer) is Int8RotLinear and layer.group == 256 and torch.equal(layer.weight, want)
    assert torch.equal(model(x), ref(x))
    assert sorted(n for n, _ in layer.named_buffers()) == ["weight", "weight_scale"]


def test_the_reference_reader_gives_the_same_numbers():
    ck = pytest.importorskip("comfy_kitchen.backends.eager.w4a8_int8")
    for bits in (4, 6):
        state, want = fixture(bits)
        got = ck._dequant_int4_grouped_to_int8(state["0.weight"], state["0.weight_s_rel"], state.get("0.weight_codebook"), 16)
        assert torch.equal(got, want)
        full = ck.dequantize_w4a8_int8_weight(state["0.weight"], state["0.weight_s_rel"], state["0.weight_s_channel"], state.get("0.weight_codebook"),
                                              output_dtype=torch.float32)
        assert torch.allclose(layer_of(state)[0].dequantized(), full, atol=1e-5)


def test_shifted_groups_keep_their_shift():
    state, want = fixture(4, correction=True)
    shift = state["0.weight_correction"].t().repeat_interleave(16, 1)
    rotated = want.float() * state["0.weight_s_channel"][:, None] + shift
    q, scale = layer_of(state)[0].packed().unpack()
    assert (q.float() * scale - rotated).abs().max() <= rotated.abs().max() / 127


def test_scales_stored_as_plain_bytes_and_options_nested_under_params_are_read():
    state, want = fixture(6, 32)
    state["0.weight_s_rel"] = state["0.weight_s_rel"].view(torch.uint8)
    state["0.comfy_quant"] = torch.tensor(list(json.dumps({"format": "w6a8_int8", "params": {"group_size": 32}}).encode()), dtype=torch.uint8)
    assert torch.equal(layer_of(state)[0].packed().unpack()[0], want)


def test_changes_are_folded_in_and_taken_out_again_exactly():
    state, want = fixture(4)
    layer = layer_of(state)[0]
    before = layer.dequantized()
    down, up = torch.randn(2, 256), torch.randn(5, 2)
    layer.merge_low_rank([(down, up, None)], None)
    assert type(layer) is Int8RotLinear and layer.merge_holds()
    changed = before + up @ down
    assert (layer.dequantized() - changed).abs().max() < changed.abs().max() * 0.05
    layer.restore_merge()
    assert torch.equal(layer.weight, want) and not layer.merge_holds()


def test_other_formats_are_made_from_a_packed_layer():
    state, _ = fixture(4, rows=16)
    want = layer_of(state, rows=16)[0].dequantized()
    x = torch.randn(4, 256)
    answer = x @ want.T + state["0.bias"]
    for convert in (quant.to_mxfp8, quant.to_fp8_rot):
        model = layer_of(state, rows=16)
        assert convert(model, ["0"]) == (1, 0)
        assert (model(x) - answer).abs().max() < answer.abs().max() * 0.1


@pytest.mark.parametrize("key", ["weight", "weight_s_rel", "weight_s_channel", "weight_codebook"])
def test_a_damaged_layer_is_refused_by_name(key):
    state, _ = fixture(4)
    state["0." + key] = state["0." + key][:-1]
    with pytest.raises(ValueError, match="^0: "):
        install_quantized(nn.Sequential(nn.Linear(256, 5)), state)
    state, _ = fixture(3)
    del state["0.weight_codebook"]
    with pytest.raises(ValueError, match="needs weight_codebook"):
        install_quantized(nn.Sequential(nn.Linear(256, 5)), state)


def tiny_h3(monkeypatch, fmt="asym_w4a8_int8"):
    from engine.models.h3 import server, dit
    from engine.models.h3.tests.test_training_step import TINY
    state = dit.MiniMaxH3Model(**{**TINY, "text_dim": 64}, dtype=torch.float32).state_dict()
    for prefix in ("blocks.0.attn.qkv_proj", "condition_proj"):
        rows, width = state[prefix + ".weight"].shape
        state[prefix + ".weight"] = torch.zeros(rows, width // 2, dtype=torch.int8)
        state[prefix + ".weight_s_rel"] = torch.ones(rows, width // 16).to(torch.float8_e4m3fn)
        state[prefix + ".weight_s_channel"] = torch.ones(rows)
        state[prefix + ".weight_codebook"] = torch.linspace(-9, 9, 16)
        tag = {"format": fmt, "convrot_groupsize": 64}
        state[prefix + ".comfy_quant"] = torch.tensor(list(json.dumps(tag).encode()), dtype=torch.uint8)
    monkeypatch.setattr(server.weights, "mapped", lambda *a, **kw: state)
    monkeypatch.setattr(server.weights, "header", lambda path: ({}, {}))
    return server, server.load_denoiser("tiny.safetensors")


def test_the_h3_loader_reads_the_real_widths(monkeypatch):
    _, net = tiny_h3(monkeypatch)
    assert net.condition_proj.in_features == 64
    assert isinstance(net.blocks[0].attn.qkv_proj, PackedInt8Linear)


def test_layers_unpack_once_where_the_card_has_the_room_and_stay_packed_where_it_has_not(monkeypatch):
    from backend.memory import Memory
    server, net = tiny_h3(monkeypatch)
    memory = Memory("cpu", reserve_bytes=0, free_bytes=lambda d: 10 ** 12)
    part = memory.register("h3.dit", net)
    packed_size = part.bytes
    assert not server.room_unpacked(memory, "h3.dit", net, 0), "no card: nothing to fit on"
    assert server.finish_lazy(net, None, part, unpack=False) == 0
    assert "4 bits" in server.packed_note(net) and not part.may_settle and part.bytes == packed_size
    assert server.finish_lazy(net, None, part, unpack=True) == 2
    assert server.packed_note(net) == "" and part.may_settle and part.bytes > packed_size
    assert part.bytes == server.finished_bytes(net)
    with memory.use("h3.dit") as module:
        assert isinstance(module.blocks[0].attn.qkv_proj, Int8RotLinear)


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model.", "diffusion_model."])
def test_an_int8_h3_file_is_recognized_and_loaded_whatever_stands_in_front_of_its_names(tmp_path, prefix):
    from safetensors.torch import save_file
    from backend import identify
    from engine.models.h3 import dit, server
    from engine.models.h3.tests.test_training_step import TINY
    state = {k: torch.rand(v.shape) for k, v in dit.MiniMaxH3Model(**TINY, dtype=torch.float32).state_dict().items()}
    layer = "blocks.0.attn.qkv_proj"
    rows = state[layer + ".weight"].shape[0]
    state[layer + ".weight"] = torch.randint(-9, 9, state[layer + ".weight"].shape, dtype=torch.int8)
    state[layer + ".weight_scale"] = torch.ones(rows, 1)
    state[layer + ".comfy_quant"] = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    path = tmp_path / "diffusion_models" / "merged.safetensors"
    path.parent.mkdir()
    save_file({**{prefix + k: v for k, v in state.items()}, **({"first_stage_model.x": torch.zeros(1)} if prefix else {})}, str(path))
    assert identify.fits(path, "denoiser") == identify.fits(path, "checkpoint") == ["h3:denoiser"]
    net = server.load_denoiser(path)
    assert torch.equal(net.condition_proj.weight, state["condition_proj.weight"])
    assert type(net.blocks[0].attn.qkv_proj).__name__ != "Linear"
