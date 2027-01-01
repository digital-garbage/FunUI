"""Classifier-free guidance. Both conditions go through the model in one batch."""

from typing import Callable, Dict, Optional

import torch

ModelCall = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def cfg(model_call: ModelCall, cond: torch.Tensor, uncond: Optional[torch.Tensor], scale: float,
        hooks: Optional[Dict] = None, together: bool = True, state=None) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """denoise(x, sigma) for a run. `model_call(x, sigma, context)` returns the denoised x0.

    `together` runs both conditions in one batch (faster on a GPU); False runs them one after the
    other (less memory, and the same arithmetic ComfyUI does on the CPU); `state.negative` then says whose turn it is.
    Hooks: `guidance_pre(x, sigma, cond, uncond)` may return new (cond, uncond);
    `guidance(cond_out, uncond_out, scale)` may replace the mix; `guidance_post(x0)` may return a new x0.
    """
    hooks = hooks or {}

    def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        c, u = cond, uncond
        for hook in hooks.get("guidance_pre") or ():
            changed = hook(x, sigma, c, u)
            if changed is not None:
                c, u = changed
        if u is None or scale == 1.0:
            out = model_call(x, sigma, c.to(x.device, x.dtype))
        else:
            n = x.shape[0]
            length = max(c.shape[1], u.shape[1])
            both = torch.cat([_pad(u, length).expand(n, -1, -1), _pad(c, length).expand(n, -1, -1)]).to(x.device, x.dtype)
            if together:
                res = model_call(torch.cat([x, x]), torch.cat([sigma, sigma]), both)
                u_out, c_out = res[:n], res[n:]
            else:
                if state is not None:
                    state.negative = True
                try:
                    u_out = model_call(x, sigma, both[:n])
                finally:
                    if state is not None:
                        state.negative = False
                c_out = model_call(x, sigma, both[n:])
            mix = None
            for hook in hooks.get("guidance") or ():
                mix = hook(c_out, u_out, scale)
            out = mix if mix is not None else u_out + (c_out - u_out) * scale
        for hook in hooks.get("guidance_post") or ():
            changed = hook(out)
            out = changed if changed is not None else out
        return out

    return denoise


def _pad(context: torch.Tensor, length: int) -> torch.Tensor:
    """Repeat a context to a common token length (77-token windows), as long prompts need."""
    if context.shape[1] == length:
        return context
    reps = -(-length // context.shape[1])
    return context.repeat(1, reps, 1)[:, :length]
