"""Turbo sampler as a step loop: fresh noise per step, second order late, a polish step after the last."""

import math

import torch


def step_to(x, x0, sigma, to, eta, noise):
    """One flow step from `sigma` to `to` given the picture guess `x0`; `eta` of the next point's noise is fresh `noise`."""
    sigma = sigma.to(device=x.device, dtype=x.dtype)
    to = to.to(device=x.device, dtype=x.dtype)
    implied = (x - (1 - sigma) * x0) / sigma
    if eta > 0.0:
        implied = math.sqrt(max(0.0, 1.0 - eta * eta)) * implied + eta * noise
    return (1 - to) * x0 + to * implied


def churn(x, denoised, sigma, eta, noise):
    """`denoised` changed so a sampler stepping along (x - D) / sigma takes in `eta` of fresh noise: D + sigma (e - e'), e' the blended
    noise. A nudge like Karras' churn, not the exact Turbo step."""
    sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).reshape(-1)[0]
    implied = (x - (1 - sigma) * denoised) / sigma
    keep = math.sqrt(max(0.0, 1.0 - eta * eta))
    return denoised + sigma * ((1.0 - keep) * implied - eta * noise)


def _where(hooks, steps):
    """(first step's global index, total steps of the whole run, whether this is the last stage)."""
    n0, total, last = (hooks or {}).get("stage") or (0, steps, True)
    return n0, total, last


def _probing(hooks):
    """A context that marks the model call as no step of the clip (the polish pass), so learning features stand aside."""
    state = (hooks or {}).get("state")

    class Mark:
        def __enter__(self):
            self.was = None if state is None else state.probing
            if state is not None:
                state.probing = True

        def __exit__(self, *exc):
            if state is not None:
                state.probing = self.was
    return Mark()


def _picture(hooks):
    split = (hooks or {}).get("video_of")
    return split


def _seed(hooks):
    payload = getattr((hooks or {}).get("state"), "payload", None)
    return int(payload.get("seed") or 0) if isinstance(payload, dict) else 0


def _generator(x, hooks, n0):
    g = torch.Generator(device=x.device)
    g.manual_seed(_seed(hooks) + 1000003 * (n0 + 1))
    return g


def _noise(like, generator):
    return torch.randn(like.shape, generator=generator, device=like.device, dtype=like.dtype)


def _polish(denoise, used, tail, gen, hooks):
    t = torch.as_tensor(tail, device=used.device, dtype=used.dtype)
    noisy = (1 - t) * used + t * _noise(used, gen)
    with _probing(hooks):
        return denoise(noisy, t * used.new_ones([used.shape[0]]))


def make(settings):
    """The step loop (denoise, x, sigmas, hooks) -> x."""
    n_start, n_end = settings["noise_start"], settings["noise_end"]
    order, tail = settings["second_order"], settings["polish"]

    @torch.no_grad()
    def sample(denoise, x, sigmas, hooks=None):
        steps = len(sigmas) - 1
        n0, total, last_stage = _where(hooks, steps)
        split = _picture(hooks)
        gen = _generator(x, hooks, n0)
        s_in = x.new_ones([x.shape[0]])
        before = before_h = None
        used = x
        for i in range(steps):
            for hook in (hooks or {}).get("step_before") or ():
                changed = hook(i, sigmas[i], x)
                x = changed if changed is not None else x
            sigma, to = sigmas[i], sigmas[i + 1]
            denoised = denoise(x, sigma * s_in)
            for hook in (hooks or {}).get("step_after") or ():
                hook(i, x, denoised)
            progress = (n0 + i) / max(1, total - 1)
            eta = n_start + (n_end - n_start) * progress
            h = float((sigma - to).abs())
            used = denoised
            if order > 0.0 and before is not None and before_h > 1e-7 and h > 1e-7:
                r = min(5.0, max(0.1, h / before_h))
                second = denoised + order * progress * (denoised - before) * (r / 2)
                used = second if split is None else split(denoised)[1](split(second)[0])      # the picture only
            before, before_h = denoised, h
            if float(to) == 0:
                break
            nxt = step_to(x, used, sigma, to, 0.0, None)
            if eta > 0.0:
                if split is None:
                    nxt = step_to(x, used, sigma, to, eta, _noise(x, gen))
                else:
                    xv = split(x)[0]
                    nxt = split(nxt)[1](step_to(xv, split(used)[0], sigma, to, eta, _noise(xv, gen)))     # fresh noise on the picture, none on the sound
            x = nxt
        else:
            return x
        if tail > 0.0 and last_stage:
            return _polish(denoise, used, tail, gen, hooks)
        return used

    return sample


def make_on_top(inner, settings):
    """`inner` (the chosen step loop) with Turbo's fresh noise on each answer and its polish step after the run."""
    n_start, n_end, tail = settings["noise_start"], settings["noise_end"], settings["polish"]

    @torch.no_grad()
    def sample(denoise, x, sigmas, hooks=None):
        steps = len(sigmas) - 1
        n0, total, last_stage = _where(hooks, steps)
        split = _picture(hooks)
        gen = _generator(x, hooks, n0)

        def churned(latent, sigma):
            answer = denoise(latent, sigma)
            s0 = sigma.reshape(-1)[0]
            hit = torch.nonzero(torch.isclose(sigmas.to(device=s0.device, dtype=s0.dtype), s0, rtol=1e-4))
            if not len(hit):
                return answer                                    # a call between steps (a midpoint): left alone
            i = int(hit[0])
            if i >= steps or float(sigmas[i + 1]) == 0.0:
                return answer                                    # the last step must land on the clean picture
            eta = n_start + (n_end - n_start) * ((n0 + i) / max(1, total - 1))
            if eta <= 0.0:
                return answer
            if split is None:
                return churn(latent, answer, s0, eta, _noise(latent, gen))
            lv, ans = split(latent)[0], split(answer)
            return ans[1](churn(lv, ans[0], s0, eta, _noise(lv, gen)))

        result = inner(churned, x, sigmas, hooks)
        if tail > 0.0 and last_stage:
            return _polish(denoise, result, tail, gen, hooks)
        return result

    return sample


def sample(run) -> None:
    s = run.settings
    settings = {k: float(s.get(k, d)) for k, d in (("noise_start", 0.4), ("noise_end", 0.0), ("second_order", 0.0), ("polish", 0.25))}
    for k in settings:
        settings[k] = max(0.0, min(1.0, settings[k]))
    keep = bool(s.get("keep_sampler"))

    def wrap(stepper):
        return make_on_top(stepper, settings) if keep else make(settings)

    previous = run.values.get("stepper_wrap")
    run.values["stepper_wrap"] = wrap if previous is None else (lambda fn: wrap(previous(fn)))
    run.note(f"fresh noise {settings['noise_start']:g} to {settings['noise_end']:g}"
             + ("" if keep else f", second order {settings['second_order']:g}") + (", on the chosen sampler" if keep else "")
             + (f", polish at {settings['polish']:g}" if settings["polish"] > 0 else ""))
