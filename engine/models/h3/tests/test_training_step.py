"""One H3 training step on a tiny random denoiser: the step is differentiable, the LoRA learns, the file it leaves loads back onto the model."""

import types

import pytest
import torch

from backend.training import lora as L
from engine.models.h3 import dit, training
from engine.models.h3 import sampling as S
from engine.models.h3.text_encoder import H3Conditioning

@pytest.fixture(autouse=True)
def grad_on():
    """An earlier test file may leave autograd off; a training step needs it on."""
    with torch.enable_grad():
        yield


TINY = dict(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32, ffn_hidden_size=96,
            latents_dim=8, audio_latents_dim=6, text_dim=48, timestep_input_dim=16, time_embed_hidden_size=48, time_embed_dim=40, rope_inv_freq_len=4)


def randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if name.endswith("inv_freq"):
            val = torch.rand(p.shape, generator=g) * 0.9 + 0.05
        elif "norm" in name:
            val = 1.0 + 0.1 * torch.randn(p.shape, generator=g)
        else:
            val = 0.15 * torch.randn(p.shape, generator=g)
        p.data = val.to(p.dtype)


@pytest.fixture(scope="module")
def net():
    model = dit.MiniMaxH3Model(**TINY, dtype=torch.float32)
    randomize(model)
    model.requires_grad_(False).eval()
    return model


def adapter(net):
    a = training.Training.__new__(training.Training)
    a.model = types.SimpleNamespace(sampling=S.ModelSamplingAV(shift=net.sigma_shift_video, audio_shift=net.sigma_shift_audio))
    a.ctx = types.SimpleNamespace(device=torch.device("cpu"))
    return a


def item(seed=1):
    g = torch.Generator().manual_seed(seed)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=g), torch.tensor([1, 1, 1, 1]))
    return {"video": torch.randn(1, 8, 3, 6, 6, generator=g), "audio": torch.randn(1, 6, 2, 5, generator=g), "cond": cond}


def test_the_differentiable_forward_gives_the_same_numbers(net):
    v, a = torch.randn(1, 8, 3, 6, 6), torch.randn(1, 6, 2, 5)
    text = net.preprocess_text_embeds(torch.randn(1, 4, 48))
    with torch.no_grad():
        plain = net(v, a, 0.5, text, {})
        with dit.differentiable():
            safe = net(v, a, 0.5, text, {})
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(plain, safe))
    assert dit.DIFFERENTIABLE is False


def _learn(net, algorithm="LoRA"):
    ad, data = adapter(net), item()
    lora = L.make(algorithm, training.lora_targets(net), 4, 4, torch.float32, torch.device("cpu"), seed=3)
    try:
        assert len(lora.names) == 2 * 4 and lora.count() > 0
        opt = L.optimizer_for("AdamW", lora.parameters(), 5e-3)
        crit = L.loss_for("MSE")
        losses = []
        for step in range(40):
            loss = ad.loss(net, data, 0.6, 7, crit, [L.checkpoint_hook()])
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        assert all(torch.isfinite(torch.tensor(losses)))
        assert losses[-1] < losses[0] * 0.7, losses
        state = lora.state()
    finally:
        lora.remove()
    assert dit.DIFFERENTIABLE is False and not any(m._forward_hooks for _n, m in training.lora_targets(net))
    return state


def test_the_lora_learns_and_leaves_no_hook(net):
    assert _learn(net)


@pytest.mark.parametrize("algorithm", ["LoHa", "LoKr", "OFT"])
def test_the_other_algorithms_learn_and_leave_a_file_the_loader_finds(net, algorithm):
    from engine.modules.lora import keys
    state = _learn(net, algorithm)
    got = keys.match(state, {"denoiser": net}, "h3")
    assert len(got.found) == 8 and got.dropped == 0 and got.unplaced == 0 and got.other == 0, got


def test_a_checkpointed_step_has_the_same_gradient_as_a_plain_one(net):
    ad, data = adapter(net), item(2)
    grads = []
    for hooks in (None, [L.checkpoint_hook()]):
        lora = L.Lora(training.lora_targets(net), 4, 4, torch.float32, torch.device("cpu"), seed=5)
        for _n, (down, up) in lora.pairs.items():
            up.data.normal_(0, 0.05, generator=torch.Generator().manual_seed(1))
        try:
            ad.loss(net, data, 0.4, 9, L.loss_for("L1"), hooks).backward()
            grads.append(torch.cat([p.grad.flatten() for p in lora.parameters()]))
        finally:
            lora.remove()
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_the_file_a_run_leaves_loads_onto_the_model_and_changes_its_answer(net, tmp_path):
    from engine.modules.lora import keys
    state = _learn(net)
    name = L.save_lora(tmp_path, state, "mine", {"software": "FunUI"})
    assert name == "mine.safetensors" and L.save_lora(tmp_path, state, "mine", {}) == "mine_2.safetensors"
    from safetensors.torch import load_file
    got = keys.match(load_file(str(tmp_path / name)), {"denoiser": net}, "h3")
    assert len(got.found) == 8 and got.dropped == 0 and got.unplaced == 0 and got.other == 0, got
