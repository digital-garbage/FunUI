"""Streaming at the sample station: tells the model's run to make the clip in chunks, and with a SparkStreamer adapter picked,
puts the adapter on the model the way its authors run it (role-split LoRA, RoLA attention, four consistency steps)."""

import os
from pathlib import Path

import torch

from backend.sampling.steppers import consistency
from engine.models.h3 import sampling as S
from engine.models.h3.spark import adapter as A
from engine.models.h3.spark.apply import RoleLora
from engine.models.h3.spark.rola import Rola
from engine.models.h3.spark import camera as cam_mod
from engine.models.h3.spark.cache import HistoryCache

STEPS = 4


def _stream_frames(latents):
    from engine.models.h3 import stream
    return stream.chunk_frames(latents)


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


def install_adapter(run, path, strength, move="static", amount=1.0, fps=24.0, chunk=5):
    denoiser = run.model.denoiser
    ad = parsed(path)
    A.verify(ad, denoiser)
    lora = RoleLora(ad, strength, layout_of=lambda: getattr(denoiser, "layout_now", None))
    lora.role = None                                           # follow the rows: finished chunks use the context set
    layers = lora.install(denoiser, run.hooks.additions.handles)
    rola = Rola(ad.rola["main"], chunk_latents=int(chunk), dense_chunks=int(ad.rola_config.get("dense_chunks", 2)),
                ratio=float(ad.rola_config.get("topk_ratio", 0.1)), block=int(ad.rola_config.get("block_size", 64)))

    camera = None
    if move != "static" and float(amount) != 0.0:
        camera = cam_mod.Camera(cam_mod.preset_poses(move, float(amount), 17 * 40, float(fps)))
        run.note(f"camera move {move}, amount {float(amount):g} (experimental, constants are guesses)")

    if run.values.get("few_step"):
        raise ValueError("Few-step sampling and SparkStreamer each bring their own weights and steps. Turn one of them off.")
    run.hooks.add("attention", attention_with(run, rola, camera))
    grid_ = grid()
    run.hooks.add("schedule", lambda sigmas: grid_.to(device=sigmas.device, dtype=sigmas.dtype))
    run.values["stepper_wrap"] = lambda fn: consistency
    run.values["own_steps"] = "SparkStreamer"                    # Two stages splits these steps instead of making its own
    keys = sorted({n.rsplit(".", 2)[-2] if n.count(".") > 1 else n for n in ad.lora["main"]})[:6]
    run.values["camera"] = camera
    run.note(f"{ad.label}: rank {ad.rank}, {layers} layers with two sets (main and context), RoLA on {len(ad.rola['main'])} blocks, "
             f"{STEPS} consistency steps; layer kinds {', '.join(keys)}. The RoLA blocks use the adapter's own attention, so a sparse "
             "attention (SLA, Veda, VSA) works in the other blocks only")
    return ad


def sample(run) -> None:
    s = run.settings
    history, every = int(s.get("history", 2)), int(s.get("every", 1))
    if not 1 <= history <= 5:
        raise ValueError("Streaming keeps 1 to 5 past chunks in view.")
    if every < 1:
        raise ValueError("Streaming sends the video every 1 or more chunks.")
    mode = s.get("mode", "plain")
    if mode not in ("plain", "spark", "mix"):
        raise ValueError("Streaming's mode is plain, spark or mix.")
    mix = mode == "mix"
    sha = (s.get("adapter") or "") if mode == "spark" else ""      # a file picked in another mode is not used
    if mode == "spark" and not sha:
        raise ValueError("Streaming: no file is picked for SparkStreamer adapter file. Pick one, or switch Streaming to another mode.")
    if sha:
        install_adapter(run, Path(run.ctx.model_file(sha)), float(s.get("strength", 1.0)),
                        s.get("camera", "static"), float(s.get("camera_amount", 1.0)), chunk=int(s.get("chunk", 5)))
        history = KEEP_CHUNKS
    else:
        want = int(s.get("steps", 0) or 0)
        if want > 0:
            said = set()
            def once(text):                                          # every chunk asks again
                if text not in said:
                    said.add(text)
                    run.note(text)
            def fewer(sigmas, want=want):
                if len(sigmas) - 1 < want and not run.values.get("few_step"):
                    once(f"the run has {len(sigmas) - 1} steps, so every chunk runs those and not {want}. Raise Steps for more")
                if len(sigmas) - 1 <= want:
                    return None
                if run.values.get("few_step"):                       # the adapter was trained for exactly its own noise levels
                    once(f"Few-step brings its own {len(sigmas) - 1} steps, so Steps per chunk ({want}) is not used")
                    return None
                stages = run.values.get("stages")
                def thin(sigmas):
                    if len(sigmas) - 1 <= want:
                        return sigmas
                    once(f"at most {want} steps per chunk")
                    return sigmas[torch.linspace(0, len(sigmas) - 1, want + 1).round().long()]
                if stages is not None and not stages.c2s and stages.steppe is None and stages.refine:
                    once(f"Two stages brings its own {stages.steps} and {stages.refine} steps. Steps per chunk ({want}) only counts for a chunk too small to be split")
                    stages.unsplit = thin                                # ...unless the clip turns out too small to be split
                    return None
                return thin(sigmas)
            run.hooks.add("schedule", fewer)
    motion = mode == "plain" and bool(s.get("motion_continuity", True))
    relax = None
    if mode == "plain" and s.get("relax"):
        from engine.models.h3 import relax as relaxing
        relax = relaxing.Memory()
        run.hooks.add("attention", relaxing.attention(relax, run.hooks.state))
        history = 0
    if motion:
        history = max(1, min(5, int(s.get("older_count", 1)))) if s.get("older_history") and relax is None else 0
    cached = bool(sha) or (mode == "plain" and not motion and relax is None and s.get("cache", "off") == "on")
    mix_cache = None
    if mix:
        from engine.models.h3 import mixforcing
        keep = int(s.get("mix_history", mixforcing.MAX_CHUNKS))
        if not 1 <= keep <= mixforcing.MAX_CHUNKS:
            raise ValueError(f"Mix Forcing keeps 1 to {mixforcing.MAX_CHUNKS} past chunks in view.")
        mix_cache = mixforcing.MixCache(keep, rotate=mixforcing.time_rotation(run.model.denoiser), frames=_stream_frames(int(s.get("chunk", 5))))
        run.hooks.add("attention", mixforcing.attention(mix_cache))
        history = keep
        run.note(f"Mix Forcing: {keep} past chunk(s) kept as stored keys and values, one prompt per chunk, the reference picture in every "
                 "chunk; load the Mix Forcing LoRA in the LoRA list. Attention here is plain (no sparse kernels)")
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
    run.values["streaming"] = {"timed": timed, "history": history, "anchor": mode == "plain" and bool(s.get("anchor", True)), "every": every,
                               "camera": run.values.get("camera"), "cache": run.values.get("history_cache"),
                               "motion_continuity": motion,
                               "continue_wording": mode == "plain" and bool(s.get("continue_wording", False)), "mix": mix_cache,
                               "chunk": int(s.get("chunk", 5)), "seam": s.get("seam", "alone"), "refs_each": bool(s.get("refs_each", True)), "sound": s.get("sound", "tail") if mode == "plain" else "all",
                               "past_first": bool(s.get("past_first", False)) if mode == "plain" else True,
                               "tail": max(0, int(s.get("tail", 0) or 0)) if mode == "plain" else 0}
    if relax is not None:
        run.values["streaming"].update(relax=relax, older_count=0)
        run.note(f"Relax Forcing: each chunk sees the first frames, one from the middle and the latest {'overlap' if motion else 'frame'}")
    elif motion:
        run.values["streaming"]["older_count"] = history
        run.note(f"Motion overlap between chunks, {history} older chunk(s) in view, history cache off")
    elif not mix:
        cfg = run.values["streaming"]
        view = f"the last {cfg['tail']} latent frame(s) of the chunk before" if 0 < cfg["tail"] < cfg["chunk"] else f"{history} past chunk(s)"
        run.note(f"{view} in view{', first frame kept' if cfg['anchor'] else ''}, video sent every {every} chunk(s)")


def release() -> None:
    """A request without this module: the parsed adapter it kept between runs goes from memory."""
    _kept.clear()
