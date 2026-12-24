"""The corrector on the model call: the network's capped fix is added to the picture part of H3's prediction."""

from pathlib import Path

import torch

from .network import Config, Corrector, cap

FLOOR = 0.001        # the prediction's size is never taken as smaller than this when the cap is worked out


def interval(sigma, sigmas):
    """The sigma the step ends at, from the schedule (None without one). A second call inside a step belongs to the interval it sits in."""
    if sigmas is None:
        return None
    values = sigmas.to(device="cpu", dtype=torch.float64).flatten()
    if values.numel() < 2:
        return None
    now = float(sigma.flatten()[0]) if hasattr(sigma, "flatten") else float(sigma)
    at = min(max(int((values[:-1] >= now - 1e-6).sum()) - 1, 0), values.numel() - 2)
    return float(values[at + 1])


def load(path, fast=False, big=1 << 20):
    """The network. `fast`: its big layers take the same int8 path as the model's (rotated int8 weights and the fused int8 kernels): about a
    quarter of the memory and the quick matrix product, the weights rounded to 8 bits."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(path), "pt") as handle:
        config = Config.from_metadata(handle.metadata())
    net = Corrector(config)
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    if fast:
        from backend.quant import to_int8_rot
        names = [n for n, m in net.named_modules() if isinstance(m, torch.nn.Linear) and m.in_features % 256 == 0 and m.in_features * m.out_features >= big]
        to_int8_rot(net, names, 256, "cuda" if torch.cuda.is_available() else None)
    return net.eval().requires_grad_(False)


def fix(network, picture_in, guess, sigma, sigma_next, text, strength, budget):
    """The prediction `guess` with the network's capped fix added."""
    device = next(network.parameters()).device
    z, g = picture_in.to(device, torch.float32), guess.to(device, torch.float32)
    velocity = (g - z) / sigma
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        raw = network(z, velocity, sigma, sigma_next, text.to(device, torch.float32))
    applied, _ = cap(raw, velocity, budget, FLOOR)
    return (g + sigma * strength * applied).to(guess.dtype).to(guess.device)


def sample(run) -> None:
    s = run.settings
    strength, budget = float(s.get("strength", 1.0)), float(s.get("budget", 0.5))
    sha = s.get("file") or ""
    if not sha:
        run.note("is on but no corrector file is picked, so nothing is corrected")
        return
    if strength <= 0.0:
        run.note("strength 0: nothing to do")
        return
    path = Path(run.ctx.model_file(sha))
    fast = bool(s.get("fast", True))
    net, parts = run.ctx.extra(("corrector", sha, fast), lambda: load(path, fast), lambda n: {"corrector.net": n})
    name = parts["corrector.net"]
    state = run.hooks.state
    seen = {"off": False}

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing or state.reading or seen["off"]:
            return out
        text = run.values.get("chunk_prompt")                      # a streamed chunk may be sampled with words of its own
        if text is None:
            text = run.values.get("prompt")
        nxt = interval(sigma, state.sigmas if state.stage_sigmas is None else state.stage_sigmas)
        if text is None or nxt is None or text.shape[-1] != net.config.text_dim:
            seen["off"] = True
            run.note("off this run: no step schedule, or the prompt's text states do not fit this corrector")
            return out
        picture_in, _ = state.video_of(x)
        guess, rebuild = state.video_of(out)
        with run.ctx.memory.use(name):
            fixed = fix(net, picture_in, guess, float(sigma.flatten()[0]), nxt, text if text.dim() == 3 else text[None], strength, budget)
        return rebuild(fixed)

    run.hooks.add("model_call", model_call)
    run.note(f"{path.name}, strength {strength:g}, fix capped at {budget:g} of the prediction" + (", int8 fast path" if fast else ""))
