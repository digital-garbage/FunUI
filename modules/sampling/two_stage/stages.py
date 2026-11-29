"""The wrapper around one sampling run that cuts it in two."""

import torch

from ..._core import log
from ..._core import dit_hooks

TITLE = "FunUI Two stages"


def small_grid(h, w, size):
    """The first stage's latent grid: about `size` of each side, kept even (H3 patches 2x2), never larger than the full
    one, and of the SAME shape as the full picture. Rounding each side on its own bent the shape by up to 6 percent
    (18x31 became 12x22), so the layout was decided in a squashed picture and then stretched."""
    best = None
    for h1 in range(2, h + 1, 2):
        for w1 in range(2, w + 1, 2):
            shape_error = abs(w1 / h1 - w / h) / (w / h)
            cost = 4 * shape_error + abs(h1 / h - size) + abs(w1 / w - size)
            if best is None or cost < best[0]:
                best = (cost, h1, w1)
    return (best[1], best[2]) if best else (h, w)


def takes_picture(guider):
    """LTX holds a start picture as frames of the latent that a mask keeps from being re-noised, so the first stage can carry a
    shrunk copy of both and the second the full-size ones. (H3's start pictures are conditions sized to the full picture.)"""
    return type(getattr(guider.model_patcher, "model", None)).__name__.startswith("LTX")


def _why_not(guider, latent_image, denoise_mask, sigmas, latent_shapes, steps):
    picture = takes_picture(guider)
    if denoise_mask is not None and not picture:
        return "the run has a mask"
    if latent_shapes is None or len(latent_shapes) != 2 or len(latent_shapes[0]) != 5:
        return "the latent is not a video with a soundtrack"
    if int(torch.count_nonzero(latent_image)) > 0 and not picture:
        return "the run starts from a picture, not from noise"
    if len(sigmas) - 1 < 2 or steps >= len(sigmas) - 1:
        return f"the run has {len(sigmas) - 1} step(s), too few to cut after {steps}"
    for conds in guider.original_conds.values():
        for c in conds:
            if "minimax_keyframes" in c.get("model_conds", {}) or "minimax_keyframes" in c:
                return "the shot has first/last picture pins sized to the full picture"
            if picture and ("keyframe_idxs" in c or "keyframe_idxs" in c.get("model_conds", {})):
                return "the shot has guide frames placed on the full picture"
    try:
        from ..ptd.controller import CONTROLLER_KEY
        if CONTROLLER_KEY in guider.model_options or CONTROLLER_KEY in guider.model_patcher.model_options:
            return "PTD sets its own schedule"
    except Exception:                                   # noqa: BLE001 -- no PTD module, nothing to clash with
        pass
    return None


FULL = dit_hooks.FULL


def keep_whole_schedule(executor, guider, sigmas, extra_args, *args, **kwargs):
    """SAMPLER_SAMPLE wrapper: while a stage runs, the model sees the WHOLE schedule in `sample_sigmas`, so every
    module that reads the step number, the step count or how far along the run is (Decisiveness, SLA's sparsity
    ramp, step windows) sees 8 steps and not two runs of 4."""
    full = getattr(guider, FULL, None)
    if full is not None:
        extra_args["model_options"].setdefault("transformer_options", {})["sample_sigmas"] = \
            full.to(device=sigmas.device, dtype=sigmas.dtype)       # where this stage's own schedule lives (the GPU)
    return executor(guider, sigmas, extra_args, *args, **kwargs)


_CACHE = {}


def _upscaler(name):
    """Built once per file (and per change of the file on disk); the network sits on the offload device between runs."""
    import os
    import folder_paths
    from ...latent.second_pass.nodes import FOLDER, load_upscaler
    path = folder_paths.get_full_path_or_raise(FOLDER, name)
    stamp = (path, os.path.getmtime(path))
    if _CACHE.get("stamp") != stamp:
        _CACHE.clear()
        try:
            model = load_upscaler(name)
        except RuntimeError:
            model = _ltx_upscaler(name)                 # not an H3 upscaler: Lightricks' (ComfyUI loads it, its header holds the shape)
        _CACHE.update(stamp=stamp, model=model)
    return _CACHE["model"]


def _ltx_upscaler(name):
    from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
    model = LatentUpscaleModelLoader.execute(name).result[0]
    if type(getattr(model, "model", None)).__name__ != "LatentUpsampler":
        raise RuntimeError(f"{name} is neither an H3 nor an LTX latent upscaler")
    return model


def is_ltx_upscaler(upscaler):
    return type(getattr(upscaler, "model", None)).__name__ == "LatentUpsampler"


def run_ltx_upscaler(upscaler, video):
    """Lightricks' upscaler on a video latent: the VAE's statistics take it out of the sampler's normalised space and back
    (what ComfyUI's LTXV Latent Upsampler does). Doubles the width and height."""
    import math
    import comfy.model_management as mm
    from ..._core import latent_stats
    if not latent_stats.available():
        raise RuntimeError("the LTX upscaler needs the video VAE's statistics, and no LTX video VAE has been loaded by FunUI's VAE loader")
    mm.load_models_gpu([upscaler], memory_required=math.prod(video.shape) * 3000.0)
    x = video.to(dtype=upscaler.model_dtype(), device=upscaler.load_device)
    out = upscaler.model(latent_stats.un_normalize(x))
    return latent_stats.normalize(out).to(dtype=video.dtype, device=mm.intermediate_device())


METHODS = ("bicubic", "mitchell", "catmull-rom", "lanczos", "bislerp", "bilinear", "area", "nearest-exact")


def _bc_kernel(B, C):
    """Mitchell-Netravali cubic family; Mitchell is B=C=1/3, Catmull-Rom is B=0 C=1/2. Support 2."""
    def k(x):
        x = x.abs()
        near = ((12 - 9 * B - 6 * C) * x ** 3 + (-18 + 12 * B + 6 * C) * x ** 2 + (6 - 2 * B)) / 6
        far = ((-B - 6 * C) * x ** 3 + (6 * B + 30 * C) * x ** 2 + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6
        return torch.where(x < 1, near, torch.where(x < 2, far, torch.zeros(())))
    return k, 2.0


def _lanczos_kernel(x, a=3):
    return torch.where(x.abs() < a, torch.sinc(x) * torch.sinc(x / a), torch.zeros(()))


KERNELS = {"mitchell": _bc_kernel(1 / 3, 1 / 3), "catmull-rom": _bc_kernel(0.0, 0.5), "lanczos": (_lanczos_kernel, 3.0)}


def _weights(n_in, n_out, like, kernel, support):
    """A separable filter as a matrix [n_out, n_in], rows summing to 1 (the footprint widens when shrinking, as PIL's)."""
    scale = n_in / n_out
    centre = (torch.arange(n_out, dtype=torch.float32) + 0.5) * scale
    taps = torch.arange(n_in, dtype=torch.float32) + 0.5
    d = (taps[None, :] - centre[:, None]) / max(scale, 1.0)
    w = kernel(d) * (d.abs() < support)
    return (w / w.sum(1, keepdim=True)).to(device=like.device, dtype=like.dtype)


def _filtered(video, h, w, name):
    """ComfyUI's own "lanczos" goes through 8-bit pictures, which a 24-channel latent cannot survive; these are
    the same filters done on the numbers themselves."""
    kernel, support = KERNELS[name]
    wh = _weights(video.shape[-2], h, video, kernel, support)
    ww = _weights(video.shape[-1], w, video, kernel, support)
    return torch.einsum("hH,bcfHW,wW->bcfhw", wh, video, ww)


def resize_video(video, h, w, method="bicubic"):
    """Every frame to h x w by `method`, frames independent (time is never resampled)."""
    import torch.nn.functional as F
    if tuple(video.shape[-2:]) == (h, w):
        return video
    if method == "bicubic":
        from ...latent.second_pass.nodes import downscale_to
        return downscale_to(video, h, w)
    if method in KERNELS:
        return _filtered(video.float(), h, w, method).to(video.dtype)
    b, c, f, hh, ww = video.shape
    x = video.permute(0, 2, 1, 3, 4).reshape(b * f, c, hh, ww).float()
    if method == "bislerp":
        import comfy.utils
        x = comfy.utils.bislerp(x, w, h)
    else:
        x = F.interpolate(x, size=(h, w), mode=method, **({"align_corners": False} if method == "bilinear" else {}))
    return x.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4).to(video.dtype)


def release_upscaler():
    """Called when the setup no longer uses the upscaler (another method chosen, or Two stages off): it leaves memory."""
    if _CACHE:
        _CACHE.clear()
        import gc
        gc.collect()
        try:
            import comfy.model_management
            comfy.model_management.soft_empty_cache()
        except Exception:                           # noqa: BLE001 -- nothing to free on a CPU-only box
            pass


def enlarge(video, h, w, upscaler=None, method="bicubic"):
    """The hand-over: the first stage's clean guess at the full grid. With an upscaler, its learned resize at the
    ratio that gets nearest (it works in even steps), then a bicubic trim to the exact grid; without, `method`."""
    from ...latent.second_pass.nodes import run_upscaler
    if upscaler is None:
        return resize_video(video, h, w, method)
    ratio = (h / video.shape[-2] + w / video.shape[-1]) / 2.0
    if ratio <= 1.0:
        return video
    if is_ltx_upscaler(upscaler):
        try:
            return resize_video(run_ltx_upscaler(upscaler, video), h, w)         # always 2x; trimmed to the exact grid
        except (RuntimeError, ValueError) as e:                                  # a run is not lost over the upscaler
            log.warning(TITLE, f"latent upscaler not used, bicubic instead: {e}")
            return resize_video(video, h, w)
    try:
        return resize_video(run_upscaler(upscaler, video, ratio), h, w)
    except (RuntimeError, ValueError) as e:                                      # e.g. an upscaler made for another latent size
        log.warning(TITLE, f"latent upscaler not used, bicubic instead: {e}")
        return resize_video(video, h, w)


def make_wrapper(size, steps, resize=None, method="bicubic", back_up=0.0, sampler2=None, scheduler2=None, start_sigma=0.0, refine=0, finish=False):
    def outer(executor, *args, **kwargs):
        # Every OUTER_SAMPLE wrapper behind this one belongs around the WHOLE run, not around each stage (Noise
        # merging's per-run state, Taste, STAS' report ...). They are moved to wrap the staged run as one call.
        from comfy.patcher_extension import WrapperExecutor
        rest = executor.wrappers[executor.idx + 1:]
        staged = lambda *a, **k: _staged(executor.original, executor.class_obj, size, steps, resize, method, back_up, sampler2, scheduler2, start_sigma, refine, finish, *a, **k)
        return WrapperExecutor.new_class_executor(staged, executor.class_obj, rest, 0).execute(*args, **kwargs)

    return outer


def whole_range(sigmas, steps):
    """The whole schedule, 1 to 0, in `steps` steps: the run's sigmas read at evenly spaced places (its own list when the counts match)."""
    total = len(sigmas) - 1
    if steps == total:
        return sigmas
    at = torch.linspace(0, total, steps + 1, dtype=torch.float64)
    lo = at.floor().long().clamp(max=total)
    hi = (lo + 1).clamp(max=total)
    frac = (at - lo).to(device=sigmas.device, dtype=sigmas.dtype)
    lo, hi = lo.to(sigmas.device), hi.to(sigmas.device)
    return sigmas[lo] * (1 - frac) + sigmas[hi] * frac


def backed_up(sigmas, steps, amount, start=0.0):
    """The schedule for the full-size stage. The hand-over starts `amount` of the way from the cut back to the sigma
    before it: the enlarged guess gets more fresh noise, and the model is told the true noise level it now sees.
    `start` > 0 names that noise level directly (a LoRA trained to begin at 0.6 gets 0.6) and wins over `amount`; a level
    below where the first stage stopped cannot take noise away, so the back-up amount is used instead."""
    second = sigmas[steps:].clone()
    if start and float(start) > float(second[0]):
        top = float(second[0]) + 0.95 * (float(sigmas[steps - 1]) - float(second[0])) if steps >= 1 else float(sigmas[0])
        second[0] = min(float(start), top)                         # as with `amount`: never as far back as the previous step's own sigma
        return second
    amount = max(0.0, min(0.95, float(amount)))        # 1.0 would start at the previous step's own sigma: two steps with one noise level
    if amount > 0.0 and steps >= 1:
        before = sigmas[steps - 1].to(device=second.device, dtype=second.dtype)
        second[0] = second[0] + amount * (before - second[0])
    return second


def second_schedule(model_sampling, scheduler, sigmas, steps, second):
    """The full-size stage's schedule from its own scheduler: the same step count as the run, cut at the same step,
    and starting at the hand-over's sigma so the two stages join. Falls back to `second` when the curve cannot join."""
    import comfy.samplers
    own = comfy.samplers.calculate_sigmas(model_sampling, scheduler, len(sigmas) - 1)[steps:]
    own = own.to(device=second.device, dtype=second.dtype).clone()
    if len(own) != len(second):
        log.once(f"two_stage:scheduler:{scheduler}:count", log.WARNING, TITLE,
                 f"the second stage's scheduler {scheduler} gives another number of steps than the run, so the first stage's is used")
        return second
    own[0] = second[0]
    if len(own) > 1 and bool((own[1:] >= own[:-1]).any()):
        log.once(f"two_stage:scheduler:{scheduler}", log.WARNING, TITLE,
                 f"the second stage's scheduler {scheduler} cannot join the hand-over, so the first stage's is used")
        return second
    return own


def model_for_stage(patcher, stage):
    """The model a stage samples with. The base one when no LoRA is meant for this stage alone, else a clone with those
    LoRAs added: ComfyUI re-patches the weights when the next sampling call loads it, the same as for any other clone."""
    mine = [h for h in (patcher.get_attachment(dit_hooks.STAGE_PATCHES) or ()) if h[0] == stage]
    if not mine:
        return patcher
    staged = patcher.clone()
    for _stage, patches, strength in mine:
        staged.add_patches(patches, strength)
    return staged


def _staged(original, guider, size, steps, resize, method, back_up, sampler2, scheduler2, start_sigma, refine, finish, *args, **kwargs):
    run = original
    import comfy.nested_tensor
    import comfy.utils
    import latent_preview

    noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed = (list(args) + [None] * 8)[:8]
    latent_shapes = kwargs.get("latent_shapes")
    # `refine` > 0: the steps of the two stages are set here and the run's own steps only give the schedule its shape: the first
    # stage takes `steps`, the full size `refine`, and the calls are those two added. With `finish` the first stage goes through
    # the whole schedule (a finished small video) and the full size runs the last `refine` steps of it.
    if refine and not finish:
        sigmas = whole_range(sigmas, steps + int(refine))
    elif refine and finish and int(refine) >= len(sigmas) - 1:
        sigmas = whole_range(sigmas, int(refine) + 1)       # the full size takes the last `refine` steps of the schedule: it needs one more step than that
    total = len(sigmas) - 1
    cut = max(1, total - int(refine)) if refine and finish else steps
    why = _why_not(guider, latent_image, denoise_mask, sigmas, latent_shapes, cut)
    if why is None:
        _t, _c, frames, h, w = latent_shapes[0]
        h1, w1 = small_grid(h, w, size)
        if (h1, w1) == (h, w):
            why = "the first stage would be as large as the full picture"
    if why is not None:
        log.once(f"two_stage:{why}", log.WARNING if "guide frames" in why else log.INFO, TITLE, f"not used this time: {why}")
        if guider.model_patcher.get_attachment(dit_hooks.STAGE_PATCHES):
            log.alert(TITLE, f"not used this time ({why}), so the LoRAs meant for one stage are not applied")
        return run(*args, **kwargs)

    video_noise, audio_noise = comfy.utils.unpack_latents(noise, latent_shapes)
    audio_zero = torch.zeros(latent_shapes[1], dtype=latent_image.dtype, device=latent_image.device)
    # A crop of the full noise keeps its statistics (a resize would smooth them) and is fixed by the seed.
    small_noise, shapes1 = comfy.utils.pack_latents(
        (video_noise[..., :h1, :w1].contiguous(), audio_noise))
    small_mask = None
    if takes_picture(guider) and int(torch.count_nonzero(latent_image)) > 0:
        picture_video, picture_audio = comfy.utils.unpack_latents(latent_image, latent_shapes)
        small_image, _ = comfy.utils.pack_latents((resize_video(picture_video, h1, w1, "area"), picture_audio))
        if denoise_mask is not None:
            mask_video, mask_audio = comfy.utils.unpack_latents(denoise_mask, latent_shapes)
            small_mask, _ = comfy.utils.pack_latents((resize_video(mask_video, h1, w1, "area"), mask_audio))
    else:
        picture_video = None
        small_image, _ = comfy.utils.pack_latents(
            (torch.zeros(*latent_shapes[0][:3], h1, w1, dtype=latent_image.dtype, device=latent_image.device), audio_zero))
    first, second = (whole_range(sigmas, steps) if finish and refine else sigmas[:steps + 1]), backed_up(sigmas, cut, back_up, start_sigma)
    if start_sigma and abs(float(second[0]) - float(start_sigma)) > 1e-4:
        stop = float(sigmas[cut])
        log.once(f"two_stage:start:{start_sigma}:{stop:.3f}", log.WARNING, TITLE,
                 f"start level {float(start_sigma):g} not used as set: the first stage stops at {stop:.2f}, so " +
                 (f"a level below it cannot take noise away and the full size starts at {float(second[0]):.2f} from the back-up setting" if float(start_sigma) <= stop
                  else f"the full size starts at {float(second[0]):.2f}, just short of the previous step's own level"))
    if scheduler2:
        second = second_schedule(guider.model_patcher.get_model_object("model_sampling"), scheduler2, sigmas, cut, second)
    sampler_two = sampler
    if sampler2:
        import comfy.samplers
        sampler_two = comfy.samplers.sampler_object(sampler2)       # ponytail: replaces the whole sampler, so the FunUI Sampler's step modifiers run in stage 1 only
    raw_conds = {k: [c.copy() for c in v] for k, v in guider.conds.items()}

    seen = {}
    preview = None
    try:
        preview = latent_preview.prepare_callback(guider.model_patcher, steps)
    except Exception:                               # noqa: BLE001 -- only the progress bar and previews are lost
        pass

    def first_stage_callback(step, x0, x, total):
        seen["x0"] = x0
        if preview is not None:
            nested = lambda t: comfy.nested_tensor.NestedTensor(comfy.utils.unpack_latents(t, shapes1))
            preview(step, nested(x0), nested(x), total)

    upscaler = None
    if resize:
        try:
            upscaler = _upscaler(resize)
            if is_ltx_upscaler(upscaler) and not takes_picture(guider):         # takes_picture: the model is an LTX one
                log.warning(TITLE, f"latent upscaler not used, bicubic instead: {resize} is made for LTX, and this model is not LTX; pick the upscaler made for it")
                upscaler = None
            elif takes_picture(guider) and not is_ltx_upscaler(upscaler):
                log.warning(TITLE, f"latent upscaler not used, bicubic instead: {resize} is not made for LTX, and this model is; pick an upscaler made for LTX")
                upscaler = None
        except Exception as e:                      # noqa: BLE001 -- a missing file must not lose the run
            log.warning(TITLE, f"latent upscaler not used, bicubic instead: {e}")
    log.info(TITLE, f"first {steps} step(s) at latent {h1}x{w1} instead of {h}x{w}, then {len(second) - 1} at the full size")
    base_model = guider.model_patcher
    first_model, second_model = model_for_stage(base_model, "First"), model_for_stage(base_model, "Second")
    whole = sigmas.clone()
    if not (finish and refine):
        whole[steps:] = second.to(whole)           # the schedule the model sees follows the second stage's own
        whole[steps] = second[0]                    # the step index is found by sigma, so the schedule the model sees holds the one it is called at
    setattr(guider, FULL, None if (finish and refine) else whole)      # a finished first stage and the refine pass are each a run of their own
    setattr(guider, dit_hooks.STAGE, 1)
    guider.model_patcher = first_model
    try:                                            # everything from here to the end: an error between the stages (enlarging) must not leave the stage-1 model on a guider ComfyUI may cache
        run(small_noise, small_image, sampler, first, small_mask, first_stage_callback, disable_pbar, seed,
             latent_shapes=shapes1)
        if "x0" not in seen:
            raise RuntimeError("the first stage gave no clean guess to hand over")

        video, audio = comfy.utils.unpack_latents(seen["x0"], shapes1)
        done = guider.model_patcher.model.process_latent_out(comfy.nested_tensor.NestedTensor((video, audio)).cpu())
        video, audio = done.unbind()
        enlarged = enlarge(video, h, w, upscaler, method)
        if picture_video is not None and denoise_mask is not None:
            keep = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[0].to(enlarged.device, enlarged.dtype)        # 1 = free, 0 = the picture's own frames
            enlarged = enlarged * keep + picture_video.to(enlarged.device, enlarged.dtype) * (1 - keep)
        handed, _ = comfy.utils.pack_latents(
            (enlarged.to(latent_image.device, latent_image.dtype), audio.to(latent_image.device, latent_image.dtype)))

        guider.conds = raw_conds                        # the first stage encoded the originals for its own size
        shifted = None
        if callback is not None:
            def shifted(step, x0, x, total):
                return callback(step + steps, x0, x, total + steps)
        setattr(guider, dit_hooks.STAGE, 2)
        guider.model_patcher = second_model
        return run(noise, handed, sampler_two, second, denoise_mask, shifted, disable_pbar, seed, latent_shapes=latent_shapes)
    finally:
        guider.model_patcher = base_model
        setattr(guider, FULL, None)
        setattr(guider, dit_hooks.STAGE, None)
