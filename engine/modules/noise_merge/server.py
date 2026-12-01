"""Step merging on the model's answer, or on the starting noise."""

import math
import random
import time

import torch

from shared import blocks as B


def merge(base, other, strength):
    """base + strength * (other - base), rescaled so each clip keeps the base's spread (std around its own mean): a plain mix
    of two independent answers is flatter."""
    mixed = base + strength * (other - base)
    dims = tuple(range(1, base.dim()))
    base_std = base.float().std(dim=dims, keepdim=True)
    mixed_std = mixed.float().std(dim=dims, keepdim=True).clamp(min=1e-8)
    mean = mixed.float().mean(dim=dims, keepdim=True)
    return ((mixed.float() - mean) * (base_std / mixed_std) + mean).to(base.dtype)


def second_input(x, a, sigma, seed, step, fresh):
    """The input for picture B. Rectified flow: x = (1 - sigma) picture + sigma noise. A's answer is the picture; the noise is the
    step's own noise (what is left of x once A's picture is taken out) turned `fresh` of the way toward the second seed's noise,
    at unit variance. fresh 1 is all second-seed noise, 0 hands back x."""
    if sigma < 1e-4:
        return x
    own = (x.float() - (1.0 - sigma) * a.float()) / sigma
    gen = torch.Generator().manual_seed(int(seed) + 7919 * int(step))
    other = torch.randn(x.shape, generator=gen).to(device=x.device)
    theta = fresh * math.pi / 2
    noise = math.cos(theta) * own + math.sin(theta) * other
    return ((1.0 - sigma) * a.float() + sigma * noise).to(x.dtype)


def _sound(packed, video):
    """The part of a packed [B, 1, N] result that follows the picture (H3's sound), or None."""
    if getattr(packed, "dim", None) is None or packed.dim() != 3:
        return None
    n = video[0].numel()
    return packed[..., n:] if packed.shape[-1] > n else None


def _resized(video, shape):
    """`video` [B, C, T, H, W] brought to `shape` (only the picture's height and width may differ), or None."""
    if video.dim() != 5 or len(shape) != 5 or tuple(video.shape[:3]) != tuple(shape[:3]):
        return None
    return torch.nn.functional.interpolate(video.float(), size=tuple(shape[2:]), mode="trilinear", align_corners=False).to(device=video.device, dtype=video.dtype)


def mix_noise(noise, other, strength):
    """cos(t) noise + sin(t) other, t = strength * 90 degrees: two independent unit-variance noises stay unit variance (a plain
    average would shrink to 71% at an even mix, and the model reads that as a calmer, blurrier start)."""
    theta = strength * math.pi / 2
    return (math.cos(theta) * noise + math.sin(theta) * other.to(device=noise.device, dtype=noise.dtype)).to(noise.dtype)


def sample_noise(run, strength, chosen):
    seed = chosen if chosen >= 0 else random.randrange(2 ** 31)

    def edit(noise):
        gen = torch.Generator().manual_seed(seed)
        run.note(f"starting noise mixed with the second seed's ({seed}) at strength {strength:.2f}, no extra pass")
        return [mix_noise(n, torch.randn(n.shape, generator=gen), strength) for n in noise]

    previous = run.values.get("noise_edit")
    run.values["noise_edit"] = edit if previous is None else (lambda noise: edit(previous(noise)))


def sample(run) -> None:
    s = run.settings
    strength = float(s.get("strength", 0.5))
    chosen = int(s.get("seed", -1))
    if s.get("what") == "noise":
        if strength <= 0.0:
            run.note("off: strength is 0")
            return
        return sample_noise(run, strength, chosen)
    wanted, problems = B.parse_blocks(s.get("steps"), 100000)
    wanted = {i - 1 for i in wanted if i >= 1}
    for p in problems:
        run.note(f"ignored step entry: {p}")
    if not wanted:
        run.note("off: no valid steps named")
        return
    b_first = s.get("order", "b_into_a") == "b_into_a"
    with_sound, fresh = bool(s.get("sound", True)), float(s.get("fresh", 1.0))
    parallel = s.get("what") == "parallel"
    last = max(wanted)
    state = run.hooks.state
    live = {"seed": chosen if chosen >= 0 else random.randrange(2 ** 31), "merged": 0, "prev": None}
    run.note(f"{'second run, ' if parallel else ''}steps {s.get('steps')}, strength {strength:.2f}, second seed {live['seed']}")

    def mixed_with(out, out_b, strength):
        (video_a, rebuild_a), (video_b, rebuild_b) = state.video_of(out), state.video_of(out_b)
        tail_a, tail_b = _sound(out, video_a), _sound(out_b, video_b)
        base, other, base_tail, other_tail, rebuild = (video_a, video_b, tail_a, tail_b, rebuild_a) if b_first else (video_b, video_a, tail_b, tail_a, rebuild_b)
        merged = rebuild(merge(base, other, strength).to(base.dtype))
        if with_sound and base_tail is not None and other_tail is not None:
            n = merged.shape[-1] - base_tail.shape[-1]
            merged = torch.cat([merged[..., :n], merge(base_tail, other_tail, strength).to(merged.dtype)], dim=-1)
        return merged

    forced = {"embeds": None}

    def force(embeds):
        """Simultaneous actions: the words this pass reads are one option's whole prompt."""
        got = forced["embeds"]
        return embeds if got is None or got.shape != embeds.shape else got.to(device=embeds.device, dtype=embeds.dtype)

    run.hooks.text_edits.insert(0, force)             # first: whatever edits follow still work on the option's words
    options_of = run.values.get("options") if not parallel else None

    def second_x(x, out_a, now, step, mix):
        """B's input: A's picture re-noised at this step's level, the noise turned `mix` of the way toward the second seed's."""
        video_x, rebuild_x = state.video_of(x)
        video_a = state.video_of(out_a)[0]
        tail_a = _sound(out_a, video_a)
        x_b = rebuild_x(second_input(video_x, video_a.detach(), now, live["seed"], step, mix))
        if tail_a is not None and with_sound:
            n = x_b.shape[-1] - tail_a.shape[-1]
            x_b = torch.cat([x_b[..., :n], second_input(x[..., n:], tail_a.detach(), now, live["seed"] + 1, step, mix)], dim=-1)
        return x_b

    def answer_option(call, k, options, x, sigma, rest, probe):
        forced["embeds"], state.pinned = options[k], True
        was = state.probing
        state.probing = probe or was
        try:
            return call(x, sigma, *rest)
        finally:
            forced["embeds"], state.pinned, state.probing = None, False, was

    def simultaneous(call, x, sigma, rest):
        """The step answered once per [A|B] option (same picture and noise, a prompt holding only that option) and merged, or None."""
        options = options_of() if callable(options_of) else None
        if not options or len(options) < 2 or options[0].shape != options[1].shape:
            return None
        now = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
        base_k, other_k = (0, 1) if b_first else (1, 0)
        only = base_k if strength <= 0.0 else other_k if strength >= 1.0 and fresh >= 1.0 else None
        outs, x_k = {}, x
        for k in ((only,) if only is not None else (0, 1)):
            outs[k] = answer_option(call, k, options, x_k, sigma, rest, probe=(k == 1 and only is None))
            if k == 0 and fresh > 0.0 and only is None:
                x_k = second_x(x, outs[0], now, state.step, fresh)
        live["merged"] += 1
        if only is not None:
            run.note(f"step {state.step + 1}: only {'AB'[only]} read (strength {strength:.2f}, new noise {fresh:.2f}), nothing to merge")
            return outs[only]
        run.note(f"step {state.step + 1}: both actions answered separately, merged at {strength:.2f}")
        return mixed_with(outs[0], outs[1], strength)

    def model_call(call, x, sigma, *rest):
        if (options_of is not None and strength >= 0.0 and not state.probing and state.step in wanted and not state.pinned):
            got = simultaneous(call, x, sigma, rest)
            if got is not None:
                return got
        out = call(x, sigma, *rest)
        step = state.step
        if strength <= 0.0 or state.probing or step > last or (step not in wanted and not parallel):
            return out                                    # strength 0 keeps your own answer: no second pass to blend in
        video_x, rebuild_x = state.video_of(x)
        video_a, rebuild_a = state.video_of(out)
        tail_a = _sound(out, video_a)
        now = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
        if parallel:
            # The second run: each step's input is its own last answer (zero at the start) re-noised with the second seed's noise,
            # the way a few-step sampler chains its steps.
            prev = live["prev"] or (torch.zeros_like(video_a), torch.zeros_like(tail_a) if tail_a is not None else None)
            if prev[0].shape != video_a.shape:
                prev = (_resized(prev[0], video_a.shape), prev[1])      # Two stages: the second run moves to the full size too
                if prev[0] is None:
                    run.note("inactive: the latent changed size during the run, so the second run was dropped")
                    return out
            base_v, base_t, mix = prev[0], prev[1], 1.0
        else:
            base_v, base_t, mix = video_a.detach(), tail_a, fresh
        x_b = rebuild_x(second_input(video_x, base_v, now, live["seed"], step, mix))
        if tail_a is not None and with_sound:
            n = x_b.shape[-1] - tail_a.shape[-1]
            x_b = torch.cat([x_b[..., :n], second_input(x[..., n:], base_t.detach(), now, live["seed"] + 1, step, mix)], dim=-1)
        began, state.probing = time.perf_counter(), True
        try:
            out_b = call(x_b, sigma, *rest)
        finally:
            state.probing = False
        took = time.perf_counter() - began
        video_b = state.video_of(out_b)[0]
        if parallel:
            tail_b = _sound(out_b, video_b)
            live["prev"] = (video_b.detach(), None if tail_b is None else tail_b.detach())
            if step not in wanted:
                return out
        live["merged"] += 1
        diff = float((video_a - video_b).norm() / video_a.norm().clamp(min=1e-8))
        run.note(f"step {step + 1}: second answer differs from the first by {diff:.1%}, merged at {strength:.2f}"
                 f"{' (picture and sound)' if tail_a is not None and with_sound else ''}; the second pass took {took:.1f}s")
        return mixed_with(out, out_b, strength)

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 == state.steps and not live["merged"]:
            run.note("inactive: no step of this run matched the steps you named")

    run.hooks.add("step_after", report)
