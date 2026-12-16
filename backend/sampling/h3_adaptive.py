"""H3 Adaptive: a limited, variable-step velocity predictor for short rectified flows.

One evaluation per interval. The first interval at each size is Euler. Subsequent
video steps extrapolate the velocity only as far as recent evaluations support.
The audio stream follows the model's own packed Euler update throughout.
"""

import torch


def _norm(x):
    return torch.linalg.vector_norm(x, dim=tuple(range(1, x.ndim)), keepdim=True)


def _predict(v, previous, last_change, ratio, previous_ratio):
    """Average velocity over the next interval. All trust decisions stay on the device."""
    change = v - previous
    # Linear velocity gives the variable-step Adams-Bashforth term h / (2 h_prev).
    # Do not project a short observation over an arbitrarily long final interval.
    speed = _norm(v) + _norm(previous)
    distance = _norm(change)
    if last_change is None:
        # Only two evaluations so far. Opposing velocities cancel the extrapolation.
        trust = (1 - distance / speed.clamp_min(1e-8)).clamp(0, 1)
    else:
        # Does the last slope predict this velocity change, including a smooth
        # crossing through zero? A slope reversal gives an Euler step.
        expected = previous_ratio * last_change
        error = _norm(change - expected)
        trust = (1 - error / (distance + _norm(expected)).clamp_min(1e-8)).clamp(0, 1)
    # Limit the correction to half the mean speed of the last two evaluations.
    gain = torch.minimum(0.5 * ratio.clamp(max=2) * trust, 0.25 * speed / distance.clamp_min(1e-8))
    return v + gain * change, change


def h3_adaptive(denoise, x, sigmas, hooks=None):
    hooks = hooks or {}
    split = hooks.get("video_of")
    s_in = x.new_ones([x.shape[0]])
    previous = change = prev_h = prev_ratio = None
    for i in range(len(sigmas) - 1):
        sigma, nxt = sigmas[i], sigmas[i + 1]
        for hook in hooks.get("step_before") or ():
            replacement = hook(i, sigma, x)
            if replacement is not None:
                x = replacement
        clean = denoise(x, sigma * s_in)
        # Half-precision networks still benefit from float32 differences at closely spaced sigmas.
        s = sigma.float().clamp_min(1e-8)
        h = s - nxt.float()
        picture, rebuild = split(clean) if split else (clean, lambda y: y)
        noisy = split(x)[0] if split else x
        velocity = (picture.float() - noisy.float()) / s
        if previous is not None:
            ratio = h / prev_h.clamp_min(1e-8)
            predicted, change = _predict(velocity, previous, change, ratio, prev_ratio)
            # Express the correction as a clean prediction for the step hooks and
            # for non-spectral hand-offs, which take this prediction instead of x.
            picture = picture.float() + s * (predicted - velocity)
            clean = rebuild(picture.to(clean.dtype))
            prev_ratio = ratio
        previous, prev_h = velocity, h
        for hook in hooks.get("step_after") or ():
            hook(i, x, clean)
        # The stage can stop above zero. Keep the residual noise at that exact level.
        x = torch.lerp(clean.float(), x.float(), nxt.float() / s).to(x.dtype)
    return x
