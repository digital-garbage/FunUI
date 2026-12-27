import pytest

torch = pytest.importorskip("torch")

from backend.quant import Int8RotLinear, hadamard, install_quantized, read_tag  # noqa: E402

ck = pytest.importorskip("comfy_kitchen.backends.eager.quantization")


def make(out_f=48, in_f=512, group=256, seed=0):
    torch.manual_seed(seed)
    w = torch.randn(out_f, in_f) * 0.05
    w[3, 7] = 4.0                                         # an outlier, the case rotation exists for
    q, scale = ck.quantize_int8_convrot_weight(w, group)
    return w, q, scale


def test_hadamard_matches_comfy_kitchen_and_is_its_own_inverse():
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    for n in (4, 16, 64, 256):
        h = hadamard(n)
        assert torch.allclose(h, _build_hadamard(n), atol=1e-7)
        assert torch.allclose(h @ h, torch.eye(n), atol=1e-6)
    with pytest.raises(ValueError):
        hadamard(128)


def test_int8_rot_linear_matches_the_dequantized_weight():
    w, q, scale = make()
    layer = Int8RotLinear(512, 48, True, 256)
    layer.weight.copy_(q)
    layer.weight_scale.copy_(scale.reshape(48, 1))
    layer.bias.data.normal_()
    ref_w = ck.dequantize_int8_convrot_weight(q, scale, 256)
    assert torch.allclose(layer.dequantized(), ref_w, atol=1e-6)
    x = torch.randn(5, 512)
    want = torch.nn.functional.linear(x, ref_w, layer.bias)
    layer.exact_input = True
    assert (layer(x) - want).abs().max() < 1e-4
    assert (ref_w - w).abs().max() < 0.05                 # and the int8 copy is close to the original
    # by default the input is cut to int8 too, exactly as ComfyUI runs these files
    layer.exact_input = False
    for shape in ((5, 512), (2, 7, 512), (1, 512)):
        x = torch.randn(*shape) * 3
        comfy = ck.int8_linear(x, q, scale, layer.bias, x.dtype, convrot=True, convrot_groupsize=256)
        assert torch.equal(layer(x), comfy)
        assert (layer(x) - torch.nn.functional.linear(x, ref_w, layer.bias)).abs().max() < 0.2


def test_install_swaps_tagged_layers_and_refuses_unknown_formats():
    w, q, scale = make()
    model = torch.nn.Sequential(torch.nn.Linear(512, 48), torch.nn.Linear(48, 4))
    tag = torch.tensor(list(b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'), dtype=torch.uint8)
    state = {"0.weight": q, "0.weight_scale": scale.reshape(48, 1), "0.bias": torch.zeros(48), "0.comfy_quant": tag,
             "1.weight": torch.randn(4, 48), "1.bias": torch.zeros(4)}
    assert read_tag(tag)["convrot"] is True
    rest = install_quantized(model, state)
    model.load_state_dict(rest, strict=True)
    assert isinstance(model[0], Int8RotLinear)
    x = torch.randn(2, 512)
    assert torch.equal(model[0](x), ck.int8_linear(x, q, scale.reshape(48, 1), model[0].bias, x.dtype,
                                                   convrot=True, convrot_groupsize=256))
    bad = dict(state, **{"0.comfy_quant": torch.tensor(list(b'{"format": "mystery"}'), dtype=torch.uint8)})
    with pytest.raises(ValueError, match="mystery"):
        install_quantized(torch.nn.Sequential(torch.nn.Linear(512, 48), torch.nn.Linear(48, 4)), bad)


def test_nvfp4_matches_comfy_kitchen_including_awq_smoothing():
    from backend.quant import NVFP4Linear, dequantize_nvfp4
    torch.manual_seed(1)
    w = torch.randn(200, 96)                                   # 200 rows: not a multiple of the 128-row tiles
    tensor_scale = (w.abs().max() / (6.0 * 448.0)).float()
    q, blocks = ck.quantize_nvfp4(w, tensor_scale, pad_16x=False)
    ref = ck.dequantize_nvfp4(q, tensor_scale, blocks, torch.float32)
    assert torch.equal(dequantize_nvfp4(q, tensor_scale, blocks), ref)
    assert (ref - w).abs().mean() < 0.15                      # 4-bit, so only roughly the original
    model = torch.nn.Sequential(torch.nn.Linear(96, 200))
    smooth = (torch.rand(96) + 0.5).bfloat16()
    tag = torch.tensor(list(b'{"format": "nvfp4", "full_precision_matrix_mult": true}'), dtype=torch.uint8)
    state = install_quantized(model, {"0.weight": q, "0.weight_scale": blocks, "0.weight_scale_2": tensor_scale,
                                      "0.pre_quant_scale": smooth, "0.bias": torch.zeros(200), "0.comfy_quant": tag})
    model.load_state_dict(state, strict=True)
    assert isinstance(model[0], NVFP4Linear)
    x = torch.randn(3, 96)
    want = torch.nn.functional.linear(x * smooth.float(), ref)
    assert (model[0](x) - want).abs().max() < 1e-4


def test_int8_embedding_and_building_on_meta():
    from backend.quant import Int8Embedding
    torch.manual_seed(2)
    table = torch.randn(50, 32)
    scale = table.abs().amax(dim=1, keepdim=True) / 127
    q = torch.round(table / scale).clamp(-127, 127).to(torch.int8)
    with torch.device("meta"):
        model = torch.nn.Sequential(torch.nn.Embedding(50, 32))
    tag = torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)
    state = install_quantized(model, {"0.weight": q, "0.weight_scale": scale, "0.comfy_quant": tag})
    assert model[0].weight.is_meta                             # nothing allocated before the load
    model.load_state_dict(state, strict=True, assign=True)
    assert isinstance(model[0], Int8Embedding)
    ids = torch.tensor([[0, 7, 49]])
    ref = ck.dequantize_int8_simple(q, scale)[ids]
    assert torch.allclose(model[0](ids), ref, atol=1e-6)
    assert (model[0](ids) - table[ids]).abs().max() < scale.max()


def test_mapped_weights_read_from_the_file_and_refuse_damage(tmp_path):
    from safetensors.torch import save_file
    from backend.weights import WeightsError, mapped
    tensors = {"a.weight": torch.randn(3, 4).bfloat16(), "a.q": torch.randint(-100, 100, (5,), dtype=torch.int8),
               "b.scale": torch.tensor(2.5), "b.fp8": torch.randn(4).to(torch.float8_e4m3fn)}
    path = tmp_path / "w.safetensors"
    save_file(tensors, str(path))
    got = mapped(path)
    for k, v in tensors.items():
        assert got[k].dtype == v.dtype and torch.equal(got[k].float(), v.float())
    assert set(mapped(path, "a.")) == {"weight", "q"}
    got["a.weight"].mul_(0)                                   # a private map: the file stays as it was
    assert torch.equal(mapped(path)["a.weight"], tensors["a.weight"])
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    head = raw[8:8 + n].replace(b'"shape":[3,4]', b'"shape":[3,5]')
    (tmp_path / "bad.safetensors").write_bytes(raw[:8] + head + raw[8 + n:])
    with pytest.raises(WeightsError):
        mapped(tmp_path / "bad.safetensors")


def test_full_precision_keeps_int8_layer_inputs_in_float():
    """A text encoder (ComfyUI loads those with full-precision matmuls) reads int8 weights but keeps float inputs."""
    w, q, scale = make()
    state = {"0.weight": q, "0.weight_scale": scale, "0.bias": torch.zeros(48),
             "0.comfy_quant": torch.tensor(list(b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'), dtype=torch.uint8)}
    for full in (False, True):
        model = torch.nn.Sequential(torch.nn.Linear(512, 48))
        rest = install_quantized(model, dict(state), full_precision=full)
        model.load_state_dict(rest, strict=True)
        assert model[0].exact_input is full
    x = torch.randn(3, 512) * 3
    ref = torch.nn.functional.linear(model[0].rotate(x), model[0].weight.float()) * model[0].weight_scale.reshape(-1)
    assert torch.allclose(model[0](x), ref, atol=1e-5)


def test_int8_with_rotation_made_from_a_float_layer_matches_it_closely():
    from backend import quant as Q
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 48)
    lin.weight.data[3, 7] = 40.0                                   # a lone huge weight: what the rotation spreads out
    layer = Q.int8_rot_from_linear(lin, group=256)
    assert layer.weight.dtype == torch.int8 and layer.weight_scale.shape == (48, 1)
    x = torch.randn(5, 256)
    want = lin(x)
    layer.exact_input = True
    assert (layer(x) - want).abs().max() < 0.05 * want.abs().max()
    assert torch.allclose(layer.dequantized(), lin.weight, atol=0.2)
    net = torch.nn.Sequential(torch.nn.Linear(256, 8), torch.nn.Linear(100, 8))
    done, odd = Q.to_int8_rot(net, ["0", "1"])
    assert (done, odd) == (1, 1) and isinstance(net[0], Q.Int8RotLinear) and isinstance(net[1], torch.nn.Linear)


def test_a_float8_tagged_layer_with_one_scale_runs_as_the_widened_weight():
    from backend.quant import FP8TensorLinear
    torch.manual_seed(2)
    w = torch.randn(48, 512)
    scale = (w.abs().max() / 448.0).reshape(1)                  # ComfyUI keeps a [1]-shaped scale
    q = (w / scale).to(torch.float8_e4m3fn)
    model = torch.nn.Sequential(torch.nn.Linear(512, 48), torch.nn.Linear(48, 4))
    tag = torch.tensor(list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)
    state = {"0.weight": q, "0.weight_scale": scale, "0.bias": torch.zeros(48), "0.comfy_quant": tag,
             "1.weight": torch.randn(4, 48), "1.bias": torch.zeros(4)}
    rest = install_quantized(model, state)
    model.load_state_dict(rest, strict=True)
    assert isinstance(model[0], FP8TensorLinear)
    x = torch.randn(3, 512)
    want = torch.nn.functional.linear(x, q.float() * scale, torch.zeros(48))
    assert torch.allclose(model[0](x), want, atol=1e-4)
    assert (model[0](x) - torch.nn.functional.linear(x, w, torch.zeros(48))).abs().max() < 0.08 * want.abs().max()         # and close to the original weights (float8 keeps three bits of mantissa)
    with_input = dict(state, **{"0.input_scale": torch.tensor([0.01])})
    fresh = torch.nn.Sequential(torch.nn.Linear(512, 48), torch.nn.Linear(48, 4))
    fresh.load_state_dict(install_quantized(fresh, with_input), strict=True)
    assert fresh[0].input_scale is not None and fresh[0].input_scale.shape == ()


def _layer(o=64, i=512, seed=0, outlier=True):
    g = torch.Generator().manual_seed(seed)
    lin = torch.nn.Linear(i, o, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(o, i, generator=g) * 0.02)
        if outlier:
            lin.weight[:, 7] *= 40.0                             # one huge input channel, as real layers have
        lin.bias.copy_(torch.randn(o, generator=g) * 0.01)
    return lin


def test_nvfp4_quantizer_round_trips_through_the_reader():
    from backend.quant import dequantize_nvfp4, quantize_nvfp4
    w = torch.randn(130, 64) * 0.1
    packed, blocks, ts = quantize_nvfp4(w)
    back = dequantize_nvfp4(packed, ts, blocks)
    assert packed.shape == (130, 32) and back.shape == w.shape
    assert (back - w).norm() / w.norm() < 0.12                    # 4-bit with fp8 block scales
    exact = torch.tensor([[0.5, -1.0, 6.0, -6.0] * 4])
    p, b, t = quantize_nvfp4(exact)
    assert torch.allclose(dequantize_nvfp4(p, t, b), exact)


def test_fp8_rot_matches_the_layer_from_a_plain_and_an_int8_layer():
    from backend.quant import FP8RotLinear, int8_rot_from_linear
    lin = _layer()
    x = torch.randn(3, 5, 512)
    want = lin(x)
    for src in (lin, int8_rot_from_linear(lin, 256)):
        new = FP8RotLinear.from_layer(src, 256, device="cpu")
        got = new(x)
        assert got.shape == want.shape and (got - want).norm() / want.norm() < 0.06
        assert (new.dequantized() - lin.weight).norm() / lin.weight.norm() < 0.06


def test_the_fp4_draft_runs_only_in_the_draft_stage_and_its_low_rank_part_helps():
    from backend.quant import FP8RotLinear, draft_stage
    lin = _layer()
    with torch.no_grad():                                        # a weight with a strong low-rank part, as trained layers have
        lin.weight += torch.randn(64, 4) @ torch.randn(4, 512) * 0.05
    x = torch.randn(32, 512)
    want = lin(x)
    with_lr = FP8RotLinear.from_layer(lin, 256, device="cpu", draft_rank=8)
    tiny = FP8RotLinear.from_layer(lin, 256, device="cpu", draft_rank=1)
    plain = with_lr(x)
    with draft_stage(True):
        drafted, rough = with_lr(x), tiny(x)
    assert torch.equal(with_lr(x), plain), "outside the draft stage the fp8 weight is used"
    assert not torch.allclose(drafted, plain)
    e = lambda y: float((y - want).norm() / want.norm())
    assert e(drafted) < 0.15 and e(drafted) <= e(rough) + 1e-6
    assert with_lr.lr_down.dtype == torch.bfloat16 and with_lr.lr_up.shape == (64, 8)
    held = dict(with_lr.named_buffers())                         # buffers: moving the model to the GPU moves them too
    assert "lr_down" in held and "lr_up" in held and "draft.weight" in held


def test_to_fp8_rot_and_to_mxfp8_take_int8_layers():
    from backend.quant import FP8RotLinear, Int8RotLinear, MXFP8Linear, int8_rot_from_linear, to_fp8_rot, to_mxfp8
    net = torch.nn.Sequential(int8_rot_from_linear(_layer(), 256), int8_rot_from_linear(_layer(seed=1), 256))
    assert to_fp8_rot(net, ["0"], 256) == (1, 0) and isinstance(net[0], FP8RotLinear)
    assert to_mxfp8(net, ["1"]) == (1, 0) and isinstance(net[1], MXFP8Linear)
    assert not isinstance(net[1], Int8RotLinear)


def test_a_file_of_mxfp8_layers_is_read_from_disk(tmp_path):
    from safetensors.torch import save_file

    from backend import weights
    from backend.quant import to_mxfp8
    net = torch.nn.Sequential(_layer())
    to_mxfp8(net, ["0"])
    state = {k: v.contiguous() for k, v in net.state_dict().items()}
    assert torch.float8_e8m0fnu in {v.dtype for v in state.values()}
    try:
        save_file(state, str(tmp_path / "m.safetensors"))
    except (KeyError, ValueError):
        pytest.skip("this safetensors cannot write the scales")
    back = weights.mapped(tmp_path / "m.safetensors")
    back = back[0] if isinstance(back, tuple) else back
    for k, v in state.items():
        assert back[k].dtype == v.dtype and torch.equal(back[k].view(torch.uint8), v.view(torch.uint8))


def test_int8_layers_take_a_plain_fp4_copy_only_inside_the_draft_stage():
    from backend import quant as Q
    lin = _layer(outlier=False)
    net = torch.nn.Sequential(lin)
    Q.to_int8_rot(net, ["0"])
    layer = net[0]
    x = torch.randn(32, 512)
    plain = layer(x)
    layer.add_fp4_draft()
    assert torch.equal(layer(x), plain), "outside the draft stage it is exactly the int8 layer"
    with Q.draft_stage(True):
        drafted = layer(x)
    assert not torch.allclose(drafted, plain)
    assert float((drafted - lin(x)).norm() / lin(x).norm()) < 0.2
    assert "draft.weight" in dict(layer.named_buffers())


def test_a_run_says_when_the_fp4_copy_or_a_fast_kernel_did_not_work(monkeypatch):
    from backend import quant
    layer = quant.Int8RotLinear(256, 8, False, group=256)
    layer.weight.fill_(1)
    layer.weight_scale.fill_(0.1)
    layer.add_fp4_draft()
    before = quant.DRAFT_CALLS[0]
    layer(torch.randn(2, 256))
    assert quant.draft_report(before).startswith("fp4 was NOT used")
    with quant.draft_stage(True):
        layer(torch.randn(2, 256))
    assert "1 layer calls ran on the fp4 copy" in quant.draft_report(before)
    monkeypatch.setattr(quant, "_TURNED_OFF", {})
    monkeypatch.setattr(quant, "_BROKEN", set())
    assert quant.turned_off_report() == ""
    quant._turn_off("int8_linear", "RuntimeError: CUDA out of memory")          # a full card is not a broken kernel
    assert quant.turned_off_report() == ""
    quant._turn_off("int8_linear", "RuntimeError: boom")
    assert "int8_linear (RuntimeError: boom)" in quant.turned_off_report() and "SLOWER" in quant.turned_off_report()


def test_int8_without_the_kernel_package_is_said(monkeypatch):
    from backend import quant
    from engine.models.h3.server import slow_weights
    monkeypatch.setattr(quant, "kitchen", lambda: None)
    assert any("comfy-kitchen" in line for line in slow_weights("int8", "cuda"))
    assert not any("comfy-kitchen" in line for line in slow_weights("int8", "cpu"))


def test_the_run_says_how_many_layers_ran_on_each_path():
    from backend import quant
    plain = [quant.int8_rot_from_linear(torch.nn.Linear(32, 8), 16) for _ in range(3)]
    plain[0].add_fp4_draft()
    quant.ran_reset()
    assert quant.ran_report() == ""
    for _ in range(2):                                    # counted as layers, not as calls
        for layer in plain:
            layer(torch.randn(4, 32))
    assert quant.ran_report() == "Layers: int8 0 on the fast kernel, 3 on the plain path, which is slower"
    quant.ran_reset()
    with quant.draft_stage(True):
        plain[0](torch.randn(4, 32))
    assert quant.ran_report() == "Layers: fp4 0 on the fast kernel, 1 on the plain path, which is slower"
