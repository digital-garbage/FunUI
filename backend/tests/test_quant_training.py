"""LoRA training on stored weights: whatever format a layer is kept in, the gradient that passes through it is the one its weight gives."""
import pytest
import torch

from backend import quant
from backend.quant import FP8RotLinear, FP8TensorLinear, GGUFLinear, MXFP8Linear, NVFP4Linear
from backend.tests.test_packed_weights import fixture, layer_of
from backend.training import lora as L


@pytest.fixture(autouse=True)
def grad_on():
    with torch.enable_grad():
        yield


def linear(bias=True):
    torch.manual_seed(4)
    layer = torch.nn.Linear(256, 32, bias=bias)
    layer.weight.data = torch.randn(32, 256) * 0.05
    return layer.requires_grad_(False)


def int8():
    return quant.int8_rot_from_linear(linear())


def int8_float_input():
    layer = int8()
    layer.exact_input = True
    return layer


def mxfp8():
    return MXFP8Linear.from_linear(linear())


def fp8_rot():
    return FP8RotLinear.from_layer(linear())


def fp8():
    layer, w = FP8TensorLinear(256, 32, False), linear().weight
    layer.weight_scale = w.abs().max() / 448
    layer.weight = (w / layer.weight_scale).to(torch.float8_e4m3fn)
    return layer


def nvfp4():
    layer = NVFP4Linear(256, 32, False, False, device="meta")
    layer.weight, layer.weight_scale, layer.weight_scale_2 = quant.quantize_nvfp4(linear().weight)
    return layer


def packed():
    return layer_of(fixture(4)[0])[0]


def gguf():
    np, lib = pytest.importorskip("numpy"), pytest.importorskip("gguf")
    raw = lib.quants.quantize(linear().weight.numpy().astype(np.float32), lib.GGMLQuantizationType.Q8_0)
    layer = GGUFLinear(256, 32, False, "Q8_0", raw.shape[1])
    layer.weight = torch.from_numpy(raw.copy())
    return layer


ALL = [int8, int8_float_input, mxfp8, fp8_rot, fp8, nvfp4, packed, gguf]


@pytest.mark.parametrize("make", ALL, ids=lambda f: f.__name__)
def test_the_gradient_is_the_one_of_the_weight_and_the_answer_stays_the_same(make):
    layer = make()
    weight = layer.dequantized().float()
    x = torch.randn(2, 6, 256, requires_grad=True)
    out = layer(x)
    with torch.no_grad():
        assert torch.equal(out, layer(x)), "training and generating run the same product"
    pull = torch.randn_like(out)
    out.backward(pull)
    want = pull @ weight
    assert (x.grad - want).norm() < 1e-2 * want.norm()


@pytest.mark.parametrize("make", ALL, ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_checkpointed_block_gives_the_same_gradient_after_its_weights_have_left(make, dtype):
    grads = []
    for checkpointed in (False, True):
        layer = make()
        x = torch.randn(3, 256, generator=torch.Generator().manual_seed(1)).to(dtype).requires_grad_()
        out = L.checkpoint_hook()(0, x, layer) if checkpointed else layer(x)
        out.float().square().sum().backward()
        assert x.grad.dtype == dtype
        grads.append(x.grad)
    assert torch.equal(*grads)


def test_the_backward_uses_the_weight_the_forward_saw():
    layer = int8()
    weight = layer.dequantized()
    x = torch.randn(4, 256, requires_grad=True)
    out = layer(x)
    layer.weight, layer.weight_scale = torch.zeros_like(layer.weight), torch.zeros_like(layer.weight_scale)      # a held block goes back to system memory between the two
    out.sum().backward()
    assert torch.allclose(x.grad, torch.ones(4, 32) @ weight, atol=1e-5)


def test_a_weight_that_was_moved_during_a_generation_can_still_be_trained_through():
    layer = int8()
    with torch.inference_mode():
        layer.weight, layer.weight_scale = layer.weight.clone(), layer.weight_scale.clone()
    x = torch.randn(4, 256, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("make", [int8, mxfp8, fp8_rot, packed], ids=lambda f: f.__name__)
def test_a_lora_under_a_stored_layer_learns_what_it_learns_under_a_plain_one(make):
    """Two layers in a row, a pair on the first: its gradient has to come through the second."""
    second, first = make(), torch.nn.Linear(64, 256).requires_grad_(False)
    plain = torch.nn.Linear(256, second.out_features).requires_grad_(False)
    plain.weight.data, plain.bias.data = second.dequantized().float(), second.bias.data.clone().float()
    x, grads = torch.randn(8, 64), []
    for last in (plain, second):
        lora = L.Lora([("first", first)], 4, 4, torch.float32, torch.device("cpu"), seed=2)
        lora.pairs["first"][1].data.normal_(0, 0.1, generator=torch.Generator().manual_seed(1))
        try:
            last(torch.tanh(first(x))).sum().backward()
            grads.append(torch.cat([p.grad.flatten() for p in lora.parameters()]))
        finally:
            lora.remove()
    assert torch.nn.functional.cosine_similarity(*grads, dim=0) > 0.999


def test_outside_training_nothing_is_recorded():
    x = torch.randn(4, 256)
    assert int8()(x).grad_fn is None
    with torch.inference_mode():
        assert mxfp8()(x).grad_fn is None
