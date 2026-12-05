"""Streaming at the sample station: tells the model's run to make the clip in chunks, and with a SparkStreamer adapter picked,
puts the adapter on the model the way its authors run it (role-split LoRA, RoLA attention, four consistency steps)."""

import os
from pathlib import Path

import torch

from engine.models.h3 import sampling as S
from engine.models.h3.spark import adapter as A
from engine.models.h3.spark.apply import RoleLora
from engine.models.h3.spark.rola import Rola
from engine.models.h3.spark import camera as cam_mod
from engine.models.h3.spark.cache import HistoryCache

STEPS = 4
KEEP_CHUNKS = 5            # the adapter was trained to see the last five finished chunks (window of six)
_kept = {}


def parsed(path):
    stamp = (str(path), os.path.getmtime(path), os.path.getsize(path))
    if _kept.get("stamp") != stamp:
        _kept.clear()
        archive = A.load_archive(path)
        _kept.update(stamp=stamp, adapter=A.parse(archive, label=Path(path).name))
    return _kept["adapter"]


def grid(shift=S.SHIFT_VIDEO, steps=STEPS):
    """The adapter's own four noise levels: the uniform grid under the video's flow shift, then the clean end."""
    return torch.tensor([S.time_snr_shift(shift, 1.0 - k / steps) for k in range(steps)] + [0.0], dtype=torch.float32)


def consistency(denoise, x, sigmas, hooks=None):
    """Few-step consistency sampling: each step takes the clean guess, then noises it back to the next level with fresh noise."""
    ms = (hooks or {}).get("sampling")
    gen = torch.Generator("cpu").manual_seed(int((hooks or {}).get("seed") or 0) + 4099)
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        for hook in (hooks or {}).get("step_before") or []:
            changed = hook(i, sigmas[i], x)
            x = changed if changed is not None else x
        d0 = denoise(x, sigmas[i] * s_in)
        for hook in (hooks or {}).get("step_after") or []:
            hook(i, x, d0)
        nxt = sigmas[i + 1]
        if float(nxt) <= 0.0:
            x = d0
        else:
            noise = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(device=x.device, dtype=x.dtype)
            x = ms.noise_scaling(nxt.reshape(1).to(x.device), noise, d0)
    return x


def attention_with(run, rola=None, camera=None):
    """The one attention hook of a streamed run: the history cache (stores or adds the finished chunks' keys and values), RoLA when an
    adapter is on, and the camera move. Each part is a no-op when it is not set."""
    def attention(call, q, k, v, info=None):
        info = info or {}
        cache = run.values.get("history_cache")
        extra = None
        if cache is not None:
            if cache.capturing:
                cache.capture(info, k, v)
            else:
                extra = cache.extra(info, k)
        use_rola = rola is not None and info.get("block_index") in rola.blocks
        layout = info.get("layout")
        if camera is not None and layout is not None:
            (q2, k2, v2), P = camera.encode(q, k, v, layout)
            if use_rola:
                return rola(q2, k2, v2, {**info, "camera_decode": lambda o: camera.decode(o, P), "raw_qkv": (q, k, v)})
            return camera.decode(call(q2, k2, v2, info), P)
        if use_rola:
            return rola(q, k, v, {**info, "extra_kv": extra} if extra is not None else info)
        if extra is not None:
            k, v = torch.cat([k, extra[0]], dim=2), torch.cat([v, extra[1]], dim=2)
        return call(q, k, v, info)
    return attention


def install_adapter(run, path, strength, move="static", amount=1.0, fps=24.0):
    denoiser = run.model.denoiser
    ad = parsed(path)
    A.verify(ad, denoiser)
    lora = RoleLora(ad, strength, layout_of=lambda: getattr(denoiser, "layout_now", None))
    lora.role = None                                           # follow the rows: finished chunks use the context set
    layers = lora.install(denoiser, run.hooks.additions.handles)
    rola = Rola(ad.rola["main"], chunk_latents=5, dense_chunks=int(ad.rola_config.get("dense_chunks", 2)),
                ratio=float(ad.rola_config.get("topk_ratio", 0.1)), block=int(ad.rola_config.get("block_size", 64)))

    camera = None
    if move != "static" and float(amount) != 0.0:
        camera = cam_mod.Camera(cam_mod.preset_poses(move, float(amount), 17 * 40, float(fps)))
        run.note(f"camera move {move}, amount {float(amount):g} (experimental, constants are guesses)")

    run.hooks.add("attention", attention_with(run, rola, camera))
    grid_ = grid()
    run.hooks.add("schedule", lambda sigmas: grid_.to(device=sigmas.device, dtype=sigmas.dtype))
    run.values["stepper_wrap"] = lambda fn: consistency
    keys = sorted({n.rsplit(".", 2)[-2] if n.count(".") > 1 else n for n in ad.lora["main"]})[:6]
    run.values["camera"] = camera
    run.note(f"{ad.label}: rank {ad.rank}, {layers} layers with two sets (main and context), RoLA on {len(ad.rola['main'])} blocks, "
             f"{STEPS} consistency steps; layer kinds {', '.join(keys)}")
    return ad


def sample(run) -> None:
    s = run.settings
    history, every = int(s.get("history", 2)), int(s.get("every", 1))
    if not 1 <= history <= 5:
        raise ValueError("Streaming keeps 1 to 5 past chunks in view.")
    if every < 1:
        raise ValueError("Streaming sends the video every 1 or more chunks.")
    sha = s.get("adapter") or ""
    if sha:
        install_adapter(run, Path(run.ctx.model_file(sha)), float(s.get("strength", 1.0)),
                        s.get("camera", "static"), float(s.get("camera_amount", 1.0)))
        history = KEEP_CHUNKS
    else:
        want = int(s.get("steps", 0) or 0)
        if want > 0:
            def fewer(sigmas, want=want):
                if len(sigmas) - 1 <= want:
                    return None
                idx = torch.linspace(0, len(sigmas) - 1, want + 1).round().long()
                return sigmas[idx]
            run.hooks.add("schedule", fewer)
            run.note(f"{want} steps per chunk")
    if not sha and s.get("camera", "static") != "static":
        run.note("The camera move needs the SparkStreamer adapter, so it is ignored.")
    want_cache = s.get("cache", "auto")
    cached = want_cache == "on" or (want_cache == "auto" and bool(sha))
    if cached and run.values.get("camera") is not None:
        cached = False
        run.note("The history cache is off: it does not go with a camera move yet.")
    if cached:
        run.values["history_cache"] = HistoryCache()
        if not sha:
            run.hooks.add("attention", attention_with(run))
        run.note("history cache on: finished chunks are read once per chunk and their keys and values kept, so each step only works on the new chunk")
    from engine.models.h3 import stream as _stream
    timed = _stream.parse_timed(s.get("timed", ""))
    if timed:
        run.note(f"{len(timed)} timed prompt(s), from {timed[0][0]:g} s")
    run.values["streaming"] = {"timed": timed, "history": history, "anchor": bool(s.get("anchor", True)), "every": every,
                               "camera": run.values.get("camera"), "cache": run.values.get("history_cache"),
                               "continue_wording": bool(s.get("continue_wording", True))}
    run.note(f"{history} past chunk(s) in view{', first frame kept' if s.get('anchor', True) else ''}, video sent every {every} chunk(s)")
