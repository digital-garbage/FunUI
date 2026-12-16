"""H3 Adaptive: a limited, variable-step velocity predictor for short rectified flows.

One evaluation per interval. The first and last intervals at each size are Euler. Interior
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
    # A clip-wide norm can hide a reversal at a moving contour. Limit each
    # component independently and do not extrapolate through a sign change.
    gain = 0.25 * ratio.clamp(max=2) * trust
    limit = 0.1 * torch.minimum(v.abs(), previous.abs())
    correction = (gain * change).clamp(-limit, limit)
    return v + torch.where(v * previous > 0, correction, 0.), change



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
        s = sigma.float().clamp_min(1e-8)
        # Pass the model's own prediction to the resize or decoder. A final
        # extrapolation has no later evaluation at this size to repair it.
        if i < len(sigmas) - 2:
            h = s - nxt.float()
            picture, rebuild = split(clean) if split else (clean, lambda y: y)
            noisy = split(x)[0] if split else x
            velocity = (picture.float() - noisy.float()) / s
            if previous is not None:
                ratio = h / prev_h.clamp_min(1e-8)
                predicted, change = _predict(velocity, previous, change, ratio, prev_ratio)
                picture = picture.float() + s * (predicted - velocity)
                clean = rebuild(picture.to(clean.dtype))
                prev_ratio = ratio
            previous, prev_h = velocity, h
        for hook in hooks.get("step_after") or ():
            hook(i, x, clean)
        # The stage can stop above zero. Keep the residual noise at that exact level.
        x = torch.lerp(clean.float(), x.float(), nxt.float() / s).to(x.dtype)
    return x
