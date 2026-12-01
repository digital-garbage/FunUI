"""ALG on the conditioning pins: while the noise level is above the threshold, the pinned pictures are the low-passed ones."""

import torch


def blur_frames(latent, kappa, frame_indices=(0,)):
    """Selected frames of a [B, C, T, H, W] latent, low-passed (bilinear down then up at `kappa`). Frames outside the clip are
    skipped. None when the latent is not a shape this understands or nothing would change: the caller leaves it alone."""
    if latent is None or getattr(latent, "ndim", 0) != 5:
        return None
    _b, _c, frames, height, width = latent.shape
    wanted = sorted({int(i) for i in frame_indices if 0 <= int(i) < frames})
    if not wanted:
        return None
    factor = max(1.0, float(kappa))
    small_h, small_w = max(1, round(height / factor)), max(1, round(width / factor))
    if (small_h, small_w) == (height, width):
        return None
    out = latent.clone()
    for index in wanted:
        down = torch.nn.functional.interpolate(latent[:, :, index], size=(small_h, small_w), mode="bilinear", align_corners=False)
        out[:, :, index] = torch.nn.functional.interpolate(down, size=(height, width), mode="bilinear", align_corners=False).to(latent.dtype)
    return out


def use_blurred(sigma, threshold):
    """High sigma is early, where the shortcut gets taken; the sharp anchor comes back once sigma drops past the threshold."""
    try:
        value = float(sigma.flatten()[0]) if hasattr(sigma, "flatten") else float(sigma)
    except Exception:                            # noqa: BLE001 -- never cost a step over the guidance
        return False
    return value > float(threshold)


def sample(run) -> None:
    strength, threshold = float(run.settings.get("strength", 4.0)), float(run.settings.get("until_sigma", 0.6))
    state = run.hooks.state
    live = {"blurred": 0, "pins": None, "cache": {}}

    def model_call(call, x, sigma, *rest):
        payload = state.payload if isinstance(state.payload, dict) else None
        pins = (payload or {}).get("cond_video_latents")
        if not pins or state.probing or not use_blurred(sigma, threshold):
            return call(x, sigma, *rest)
        anchors = len((payload or {}).get("keyframes") or [])          # the pinned pictures come first in the list; reference pictures after them stay sharp
        swapped = []
        for n, z in enumerate(pins):
            if n >= anchors:
                swapped.append(z)
                continue
            hit = live["cache"].get(id(z))
            if hit is None or hit[0] is not z:
                hit = live["cache"][id(z)] = (z, blur_frames(z, strength, range(z.shape[2])) if getattr(z, "ndim", 0) == 5 else None)
            swapped.append(hit[1] if hit[1] is not None else z)
        payload["cond_video_latents"] = swapped
        try:
            live["blurred"] += 1
            return call(x, sigma, *rest)
        finally:
            payload["cond_video_latents"] = pins                  # the sharp anchors always go back

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if live["blurred"]:
            run.note(f"loosened the starting image (amount {strength:g}, until sigma {threshold:g}) on {live['blurred']} model call(s)")
        else:
            run.note("off this run: there is no pinned start picture to loosen (or the noise never reached the threshold)")

    run.hooks.add("step_after", report)
