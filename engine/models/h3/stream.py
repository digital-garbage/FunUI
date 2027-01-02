"""Streaming generation: the clip is made chunk by chunk, each chunk seeing the last few finished ones, and the growing video is
announced to the app after every chunk (or every few).

A chunk is 5 latent frames (17 video frames, the model's own decode block). Each one is an ordinary run of the sampler on a small
latent, with the last K finished chunks (clean latents and their sound) laid in front of it as condition blocks, placed on the model's
timeline just before the new chunk, and optionally the very first latent frame as an anchor. The model already reads condition blocks
this way (keyframes, reference clips), so this needs no change inside it. Quality on stock weights is untested: the model was never
trained to continue a clip this way, and the adapter made for it (SparkStreamer) needs its own cache and sampler.

Stopping a streamed run keeps what is finished: the chunk being made is dropped and the video so far is the result.
"""

import contextlib
from dataclasses import dataclass, field
import math
import time
from typing import Any

import torch

from . import live, motion_context
from .sampling import FRAME_RESCALE

CHUNK_LATENTS = 5
CHUNK_FRAMES = 17                     # video frames one block of 5 latents decodes to (the model's 17k + 5 grid)
MAX_HISTORY = 5


@dataclass
class Env:
    ctx: Any
    model: Any
    names: dict
    cond: Any
    shapes: list
    sigmas: Any
    stepper: Any
    hooks: Any
    before: Any
    after: Any
    chunks: list                            # [the chunk being made, how many there are], for the progress bar
    keyframes: list
    refs: list
    refs_first: Any
    sample_values: dict
    seed: int
    length: int
    fps: int
    config: dict = field(default_factory=dict)
    prompt: str = ""                         # the job's own prompt text
    encode: Any = None                      # text -> conditioning, for the prompts that start later in the clip
    motion: Any = None                      # clean overlap from the previous scene, used only for the first chunk
    keep_clean: bool = False                # keep the clip as it is before its look and watermark too, for the scene that continues from it


CONTINUES = "The video continues without a cut from the footage before it. Now: "


def parse_timed(text):
    """'30: a new scene' (seconds) or '1:30: a new scene' (minutes:seconds) per line -> [(seconds, prompt)] in time order."""
    import re
    out = []
    for n, line in enumerate(str(text or "").splitlines(), 1):
        if not line.strip():
            continue
        m = re.match(r"^\s*(\d+):(\d{1,2}(?:\.\d+)?)\s*:\s*(\S.*)$", line) or re.match(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*:\s*(\S.*)$", line)
        if m is None:
            raise ValueError(f"Timed prompts: line {n} must look like '30: the new prompt' (seconds) or '1:30: the new prompt'.")
        g = m.groups()
        seconds = float(g[0]) * 60 + float(g[1]) if len(g) == 3 else float(g[0])
        out.append((seconds, g[-1].strip()))
    return sorted(out, key=lambda e: e[0])


def prompt_at(timed, seconds):
    """Index of the timed prompt that rules at `seconds` (-1: the job's own prompt)."""
    at = -1
    for k, (start, _text) in enumerate(timed):
        if start <= seconds + 1e-6:
            at = k
    return at


def chunk_prompt(timed, index, frames, fps):
    """A change takes the nearest chunk start, including the very first one."""
    return prompt_at(timed, (index + .5) * frames / fps)


def chunk_frames(latents: int = CHUNK_LATENTS) -> int:
    """Video frames a chunk of `latents` latent frames decodes to: every block of 5 latent frames is 17 frames (its first latent frame is one
    picture, the others four), and a partial block at the end keeps the same pattern (the VAE's own rule)."""
    n = int(latents)
    return 4 * n - 3 * -(-n // 5)


def chunk_count(length: int, frames: int = CHUNK_FRAMES) -> int:
    return max(1, math.ceil(int(length) / frames))


def audio_lengths(chunks: int, frames: int = CHUNK_FRAMES) -> list:
    """Audio latent frames of each chunk: the running total follows the exact rate, so no sound is lost or doubled at a seam."""
    edge = lambda n: round(n * frames * FRAME_RESCALE)
    return [edge(i + 1) - edge(i) for i in range(chunks)]


SOUND_TAIL = 20                       # audio latent frames (half a second) of the chunk before that the sound-tail setting lays in view


def latent_offset(k: int) -> int:
    """The pixel frame latent frame `k` of a chunk starts at: each block of 5 latent frames is 17 pixel frames (1, then 4 each)."""
    return 17 * (k // 5) + (0 if k % 5 == 0 else 1 + 4 * (k % 5 - 1))


def history_blocks(done, i, history, anchor, frames=CHUNK_FRAMES, sound="all", first=True, tail=0):
    """Condition blocks for chunk `i`: the last `history` finished chunks, nearest last, each with its sound, at the pixel frame
    they start at relative to this chunk; plus the very first latent frame when chunk 0 is out of view. `tail` (1 or more, fewer than a
    chunk's latent frames): only that many latent frames from the end of the last chunk, in their place."""
    blocks = []
    lat = int(done[i - 1]["video"].shape[2]) if i > 0 and done else 0
    if tail and 0 < tail < lat:
        if anchor and i > 1 and done:
            blocks.append({"index": -frames * i, "latent": done[0]["video"][:, :, :1]})
        k = lat - tail
        c = done[i - 1]
        blocks.append({"index": -frames + latent_offset(k), "latent": c["video"][:, :, k:], "phase": k % 5})
        if sound == "all":
            blocks.append({"index": -frames, "audio_latent": c["audio"]})
        elif sound == "tail":
            rt = int(c["audio"].shape[-1])
            t = min(SOUND_TAIL, rt)
            blocks.append({"index": (rt - t) / FRAME_RESCALE - frames, "audio_latent": c["audio"][..., -t:]})
        return blocks
    if anchor and i > history and done:
        blocks.append({"index": -frames * i, "latent": done[0]["video"][:, :, :1]})
    for j in range(min(history, i), 0, -1):
        c = done[i - j]
        if first:
            blocks.append({"index": -frames * j, "latent": c["video"], **({"audio_latent": c["audio"]} if sound == "all" else {})})
        else:                                                   # the chunk's start picture left out: its other latent frames, placed where they were
            blocks.append({"index": -frames * j + 1, "latent": c["video"][:, :, 1:], "phase": 1})
            if sound == "all":
                blocks.append({"index": -frames * j, "audio_latent": c["audio"]})
    if sound == "tail" and i > 0:
        rt = int(done[i - 1]["audio"].shape[-1])
        t = min(SOUND_TAIL, rt)
        blocks.append({"index": (rt - t) / FRAME_RESCALE - frames, "audio_latent": done[i - 1]["audio"][..., -t:]})   # only the last bit of sound, where it ends
    return blocks


def pinned_here(keyframes, i, n, frames=CHUNK_FRAMES, before=0):
    """The pictures the clip was asked to start and end on that belong to chunk `i` of `n`, at their frame in that chunk: a start picture
    opens the first chunk, an end picture closes the last. `before`: the frames of overlap laid in front of the chunk."""
    out = []
    for k in keyframes or ():
        at_start = k["index"] <= 0
        if i == (0 if at_start else n - 1):
            out.append({**k, "index": before + (0 if at_start else frames - 1)})
    return out


def window_frames(model, previous, current, decoder, per_chunk=None, held_frames=None):
    """The pixel frames of `current` (5 latents). With the chunk before it as context the seam is not a fresh start: the window is decoded
    and only the last `per_chunk` frames (what one chunk decodes to on its own) are kept. Returns (frames, per_chunk)."""
    if previous is None:
        frames = model.decode_video(current, decoder=decoder)
        return frames, frames.shape[0]
    frames = model.decode_video(torch.cat([previous, current], dim=2), decoder=decoder)
    if held_frames is not None:
        # A partial VAE group can decode to more frames than the two pieces
        # would separately. Keep the start of the new motion at the join.
        return frames[held_frames:held_frames + per_chunk], per_chunk
    return frames[-per_chunk:], per_chunk


def run(env: Env) -> dict:
    from backend.jobs import Cancelled
    from . import server as S
    ctx, model, cfg = env.ctx, env.model, env.config
    history = max(1, min(MAX_HISTORY, int(cfg.get("history", 2))))
    motion = bool(cfg.get("motion_continuity")) and cfg.get("mix") is None
    if motion:
        history = int(cfg.get("older_count", 0))
        stages = env.sample_values.get("stages")
        if (getattr(stages, "c2s", False) or env.sample_values.get("seed_search") is not None
                or getattr(env.hooks.state, "dwd", False)):
            raise ValueError("Streaming's Continue motion between chunks does not work with Growing picture or with a pi-H3 DWD adapter. Switch one of them off.")
    anchor = bool(cfg.get("anchor", True))
    every = max(1, int(cfg.get("every", 1)))
    first_in = bool(cfg.get("past_first", True))               # the start picture of each past chunk stays in view
    tail = max(0, int(cfg.get("tail", 0) or 0))                 # only this many latent frames from the end of the last chunk (0: all)
    sound = cfg.get("sound", "all")                               # how much of the sound before each chunk it hears: all, the tail, none
    joint = cfg.get("seam", "alone") == "joint"                 # decode a chunk with the one before it as context (else on its own, as the model made it)
    lat_n = max(2, min(128, int(cfg.get("chunk", CHUNK_LATENTS))))
    cf = chunk_frames(lat_n)
    n = chunk_count(env.length, cf)
    if n * cf != env.length:
        ctx.note("Length", f"streaming makes {n * cf} frames where {env.length} were asked: it works in whole chunks of {cf}")
    lat_h, lat_w = int(env.shapes[0][-2]), int(env.shapes[0][-1])
    a_len = audio_lengths(n, cf)
    steps = len(env.sigmas) - 1
    env.chunks[1] = n
    station = {"video_decoder": None, "video_decoder_part": None}
    ctx.join("decode", model=model, values=station)
    decoder_part = station["video_decoder_part"] or env.names["h3.vae"]
    S._say(ctx, f"streaming {n} chunks of {cf} frames ({lat_n} latent frames), {'' if env.sample_values.get('stages') is not None else f'{steps} steps each, '}{'a Relax Forcing memory' if cfg.get('relax') is not None else f'{history} chunk(s) of history'}", compact="Streaming")
    video = live.LiveVideo(env.fps, ctx.job_id)
    clean = live.LiveVideo(env.fps, ctx.job_id) if env.keep_clean else None
    if clean is not None:
        clean.encode_as({"encoder": "auto"})
    cache = None if motion else cfg.get("cache")
    mix = cfg.get("mix")                                        # Mix Forcing: its own cache, attention rules and timeline (mixforcing.py)
    if mix is not None:
        cache = None
    relax = cfg.get("relax")                                   # Relax Forcing: a few frames picked from the whole clip (relax.py)
    timed = list(cfg.get("timed") or [])
    conds, used, readings = {}, set(), {}

    lead = bool(cfg.get("continue_wording", False)) and env.encode is not None and mix is None      # Mix Forcing reads one plain prompt per chunk

    def cond_of(i):
        env.sample_values["reading_index"] = i
        env.sample_values.pop("chunk_read", None)
        cond = chunk_cond(i)
        own = cond is env.cond and not env.sample_values.get("prompt_dropped")
        env.sample_values["chunk_prompt"] = None if own else getattr(cond, "embeds", None)
        env.sample_values["own_prompt"] = own                    # a module that found words in the job's prompt must not look for them in another
        return cond

    def chunk_cond(i):
        k = chunk_prompt(timed, i, cf, env.fps)
        if k >= 0:
            used.add(k)
        if freedom := env.sample_values.get("adapter_freedom"):
            env.sample_values["adapter_scale"] = freedom(timed[k][1] if k >= 0 else env.prompt)
        key = (k, lead and i > 0)
        if key not in conds:
            if env.encode is None or (k < 0 and not key[1]):
                return env.cond
            text = timed[k][1] if k >= 0 else env.prompt
            phrase = (CONTINUES if key[1] else "") + text
            read = env.sample_values.get("encode_read")
            if read:
                # Timed prompts advance monotonically. Release the previous projected layers.
                readings.clear()
                conds[key], readings[key] = read(env.encode, phrase, len(phrase) - len(text))
            else:
                conds[key] = env.encode(phrase)
            extend = env.sample_values.get("with_ideas")         # what a module added to the job's prompt belongs to every chunk
            if extend is not None:
                embeds, tags = extend(text, conds[key].embeds, conds[key].token_tags)
                conds[key] = conds[key]._replace(embeds=embeds, token_tags=tags)
            if k >= 0:
                ctx.note("Streaming", f"from {timed[k][0]:g} s the prompt is: {timed[k][1][:80]}")
        if key in readings:
            env.sample_values["chunk_read"] = readings[key]
        return conds[key]
    commits = []
    phase = {"steps": 0.0, "decode": 0.0, "sound": 0.0, "send": 0.0}       # seconds per part of the loop, for the end note
    moved = _moved(ctx)
    spent = []                                                   # seconds each chunk took, the commit pass included
    heard = []                                                   # each chunk's sound as a wave, for the growing video only                                                   # seconds each chunk took, the commit pass included
    done = []
    stations = getattr(ctx, "stations", None)
    # The finishing modules (the post station) work on each chunk as it is made, so the clip is finished when the last chunk is: its
    # segments are joined as they are, never decoded or encoded a second time.
    finishing = stations is not None and hasattr(stations, "has") and (stations.busy("post", "save") if hasattr(stations, "busy") else stations.has("post", "save"))
    finish_state = {}                                               # what a finishing module keeps between chunks (a look measured once, frames still to cut)
    def say_encoder(text):
        ctx.note("Save", text)
    if not finishing:                                               # nothing to finish still means the save setting's default: the graphics card's encoder when it works
        video.encode_as({"encoder": "auto"}, say_encoder)
    try:
        ctx.control.soft_ok = True                                  # a soft Stop ends this run with the finished chunks
    except AttributeError:
        pass
    rate = model.audio_vae.sample_rate
    pushed = 0
    sent_parts = []                                              # the parts sent, in order
    stopped = False
    per_chunk = None
    last_picture, seams = None, []
    try:
        for i in range(n):
            try:
                ctx.check_cancel()
                opening = env.motion if i == 0 else None
                if motion and i:
                    last = done[-1]
                    opening = (last["video"][:, :, -motion_context.VIDEO_STEPS:],
                               last["audio"][..., -motion_context.AUDIO_STEPS:] if sound != "none" else None)
                prefix_v = opening[0].shape[2] if opening is not None else 0
                overlap_frames = chunk_frames(prefix_v)
                # Keep picture and sound clocks aligned even for a picture-only overlap.
                prefix_a = round(overlap_frames * FRAME_RESCALE)
                if opening is not None and opening[1] is not None:
                    prefix_a = opening[1].shape[-1]
                shapes = [torch.Size([1, 24, lat_n + prefix_v, lat_h, lat_w]), torch.Size([*env.shapes[1][:-1], a_len[i] + prefix_a])]
                soft = getattr(getattr(ctx, "control", None), "soft", None)
                if soft is not None and soft.is_set() and done:
                    stopped = True
                    break
                kfs = pinned_here(env.keyframes, i, n, cf, overlap_frames)
                began = time.perf_counter()
                extra = None
                if mix is not None:
                    from .mixforcing import place
                    mix.ready_for(i)
                    mix.live = bool(mix.at)
                    extra = {"target_shift": place(i, mix.keep, cf), "fix_t": True}
                    kfs = [{**k, "index": k["index"] + extra["target_shift"]} for k in kfs]      # this mode counts frames from the oldest kept chunk
                elif relax is not None:
                    if i:
                        last = done[-1]
                        if motion:
                            kfs += relax.blocks(prefix_v, 0)
                        else:                                    # the last latent frame stands for the latest, and the sound as set
                            kfs += relax.blocks(1, latent_offset(lat_n - 1) - cf)
                            kfs += history_blocks(done, i, 1, False, cf, sound, True, 1)
                elif motion:
                    if history and i > 1:
                        # The previous chunk already supplies the clean prefix. Older
                        # chunks are placed relative to the beginning of that prefix.
                        older = history_blocks(done, i-1, history, False, cf, "all" if sound == "all" else "none")
                        kfs += [{**k, "index": k["index"] - cf + overlap_frames} for k in older]
                elif cache is not None and cache.blocks:
                    cache.live = True                              # the finished chunks are in the stored keys and values, not in the layout
                else:
                    kfs += history_blocks(done, i, history, anchor, cf, sound, first_in, tail)
                refs_here = env.refs and (i == 0 or mix is not None or bool(cfg.get("refs_each", True)))      # the reference picture stays in view of every chunk
                env.chunks[0] = i
                if cfg.get("camera") is not None:
                    cfg["camera"].origin = cf * i
                    cfg["camera"].chunk = lat_n
                env.hooks.state.step, env.hooks.state.steps, env.hooks.state.pixels = 0, steps, None
                env.sample_values["stream_chunk"] = (i, prefix_v, lat_n)
                env.sample_values["stream_chunks"] = n
                with ctx.memory.use(env.names["h3.dit"], working_bytes=S.denoise_working(shapes)):
                    v, a = env.model.denoise(
                        cond_of(i), shapes, env.seed + 7919 * i, env.sigmas, env.stepper, env.hooks.stepper(env.before, env.after), ctx.device,
                        wrap=env.hooks.wrap, state=env.hooks.state, run_hooks=env.hooks, stages=env.sample_values.get("stages"),
                        note=lambda text: ctx.note("Two stages", text) if i == 0 else None, keyframes=kfs,
                        noise_edit=env.sample_values.get("noise_edit"), stepper_wrap=env.sample_values.get("stepper_wrap"),
                        sampling=env.sample_values.get("sampling"),
                        **({"refs": env.refs} if refs_here else {}), **({"refs_first": env.refs_first} if env.refs_first and refs_here else {}),
                        cancel=ctx.check_cancel, **({"layout_extra": extra} if extra else {}),
                        **({"motion": opening} if opening is not None else {}))
                # Cache commits and clean replays are not new video.
                env.sample_values.pop("stream_chunk", None)
                ctx.check_cancel()                                   # a hard Stop: nothing after the steps (decode, sound, join) runs
                phase["steps"] += time.perf_counter() - began
                if not (torch.isfinite(v).all() and torch.isfinite(a).all()):
                    raise FloatingPointError(f"Chunk {i + 1} came out as NaN or infinity.")
                previous_video = done[-1]["video"] if done and joint else None
                previous_audio = done[-1]["audio"] if done else None
                if opening is not None:
                    previous_video, v = v[:, :, :prefix_v], v[:, :, prefix_v:]
                    if opening[1] is not None:
                        previous_audio = a[..., :prefix_a]
                    a = a[..., prefix_a:]
                    per_chunk = cf
                t_dec = time.perf_counter()
                made = env.hooks.state.pixels
                if made is not None:                                 # the last step wrote the pictures itself: no video VAE
                    frames = model.decode_video(v, pixels=made)
                    per_chunk = frames.shape[0]
                elif getattr(env.hooks.state, "dwd", False):
                    raise ValueError("The picture comes from the pi-H3 DWD adapter's last step, which was never reached.")
                else:
                    with ctx.memory.use(decoder_part):
                        frames, per_chunk = window_frames(
                            model, previous_video, v, station["video_decoder"], per_chunk,
                            held_frames=overlap_frames if opening is not None else None)
                phase["decode"] += time.perf_counter() - t_dec
                if frames.shape[0] > 1:
                    # How far the first picture of this chunk is from the last one of the chunk before, against how far neighbouring pictures
                    # inside the chunk are from each other: a seam that is many times larger than that is a chunk that did not continue.
                    inside = (frames[1:] - frames[:-1]).abs().mean().item()
                    if last_picture is not None:
                        gap = (frames[0] - last_picture.to(frames.device)).abs().mean().item()
                        seams.append(gap / max(inside, 1e-6))
                        ctx.note("Streaming", f"chunk {i + 1} starts {seams[-1]:.1f} times as far from the chunk before as its own neighbouring pictures are")
                    last_picture = frames[-1].detach().cpu()
                if motion:
                    # Keep indices for progress and cancellation, release expired latent storage.
                    if i > history:
                        done[i-history-1] = None
                    v, a = v.contiguous(), a.contiguous()
                done.append({"video": v, "audio": a})
                if relax is not None:
                    relax.add(v)
                if mix is not None:
                    mix.live = False
                    if i < n - 1:
                        t_commit = time.perf_counter()
                        mix.capturing = True
                        try:
                            with ctx.memory.use(env.names["h3.dit"], working_bytes=S.denoise_working(shapes)), _only_reading(env.hooks.state):
                                model.read_clean(cond_of(i), v, a, ctx.device, run_hooks=env.hooks, state=env.hooks.state, refs=env.refs,
                                                 sampling=env.sample_values.get("sampling"), layout_extra=extra)
                        finally:
                            mix.capturing = False
                        mix.commit(i, extra["target_shift"])
                        commits.append(time.perf_counter() - t_commit)
                if cache is not None:
                    cache.live = False
                    if i < n - 1:
                        t_commit = time.perf_counter()
                        _commit(env, cache, done, i + 1, history, anchor, lat_h, lat_w, a_len[i + 1], S, cond_of(i + 1), lat_n, cf, sound, first_in, tail)
                        commits.append(time.perf_counter() - t_commit)
                ctx.check_cancel()
                spent.append(time.perf_counter() - began)
                t_snd = time.perf_counter()
                with ctx.memory.use(env.names["h3.audio"]):
                    heard.append(window_sound(model, previous_audio, a))
                phase["sound"] += time.perf_counter() - t_snd
                if finishing:
                    post = {"pictures": frames, "sound": heard[-1], "fps": env.fps, "sample_rate": rate, "encode": None,
                            "chunk": i, "last": i == n - 1, "stream": finish_state}
                    if clean is not None:
                        post["keep_clean"] = clean.add
                    ctx.join("post", model=model, values=post)
                    frames, heard[-1] = post["pictures"], post["sound"]
                    if i == 0:
                        video.encode_as(post.get("encode") or {"encoder": "auto"}, say_encoder)             # the encoder, codec and quality the save settings ask for, part by part
                video.add(frames, S.wav_bytes(heard[-1], rate) if hasattr(ctx, "partial") else b"")    # encoded beside the next chunk's steps, with its own sound
                if commit_read := env.sample_values.get("commit_read"):
                    commit_read()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()                       # the next chunk may be another size: no fragments held between chunks
            except Cancelled:
                if ctx.control.cancel.is_set() if hasattr(getattr(ctx, "control", None), "cancel") else False:
                    raise                                           # a hard Stop: nothing is kept
                stopped = True
                break
            last = i == n - 1
            if (len(done) % every == 0 or last) and done:
                t_send = time.perf_counter()
                _push(ctx, video, heard, rate, n * cf, S, sent_parts)
                phase["send"] += time.perf_counter() - t_send
                pushed += 1
        if not done or (stopped and not video.frames):               # nothing finished, or the opening cut took all of it so far
            raise Cancelled()
        if save_read := env.sample_values.get("save_read"):
            save_read()
        sound = torch.cat(heard, dim=-1)                              # every chunk's sound was decoded once, as it was made: no second pass over all of it
        wav = S.wav_bytes(sound, rate)
        ctx.save(wav, "audio/wav")                                   # kept even if the video cannot be written
        if stopped:
            ctx.note("Streaming", f"stopped after {len(done)} of {n} chunks; the video so far is the result")
        if spent:
            mean = sum(spent) / len(spent)
            ctx.note("Streaming", f"{mean:.1f} s a chunk on average ({cf / mean:.1f} frames a second of video made)"
                                  + (f", of which {sum(commits) / max(len(commits), 1):.1f} s reading the finished chunk for the cache, history cache {cache.bytes() / 2 ** 30:.2f} GiB" if cache is not None else "")
                                  + (f", of which {sum(commits) / max(len(commits), 1):.1f} s reading the finished chunk (Mix Forcing), {mix.bytes() / 2 ** 30:.2f} GiB kept" if mix is not None and commits else "")
                                  + (f"; the card had room for fewer past chunks than asked, so the oldest were let go early {mix.dropped} time(s)" if mix is not None and mix.dropped else ""))
            k = len(spent)
            moves = _moved(ctx) - moved
            ctx.note("Streaming", f"per chunk: steps {phase['steps'] / k:.1f} s, picture decode {phase['decode'] / k:.1f} s, "
                                  f"sound {phase['sound'] / k:.1f} s, sending the longer video {phase['send'] / max(pushed, 1):.1f} s a time"
                                  + (f"; moving model parts on and off the card took {moves:.1f} s in all" if moves >= 0.5 else ""))
        if relax is not None and relax.compared + relax.guessed:
            ctx.note("Streaming", f"Relax Forcing compared middle frames for {relax.compared} chunk(s)"
                                  + (f" and took the middle one for {relax.guessed}, with no keys to compare" if relax.guessed else ""))
        ctx.note("Streaming", f"{len(done)} chunks, {video.frames} frames, the longer video was sent {pushed} time(s) while it grew")
        for k, (start, text) in enumerate(timed):
            if k not in used:
                ctx.note("Streaming", f"the timed prompt at {start:g} s was not used: chunks change the prompt only at their start, every "
                                      f"{cf / env.fps:.1f} s, and none came close enough to {start:g} s ({text[:60]})")
        untouched = {}
        if clean is not None and clean.frames:
            try:
                untouched["clean"] = [ctx.save(clean.snapshot(wav), "video/mp4")]
            except (OSError, ValueError) as exc:
                ctx.note("Save", f"the frames as generated could not be kept, so a scene that continues from this one starts from the finished video ({exc})")
        if hasattr(ctx, "partial"):
            _push(ctx, video, heard, rate, n * cf, S, sent_parts, wait=True)      # what is left unsent, and every part before it is out
            return {"video_parts": list(sent_parts), **untouched}                  # the app joins the parts on its own computer: nothing is decoded or joined here
        return {"video": [ctx.save(video.snapshot(wav), "video/mp4")], **untouched}          # the parts are joined as they are: a streamed run never encodes the finished clip again
    finally:
        env.sample_values.pop("stream_chunk", None)
        finish_memory = env.sample_values.pop("finish_persistence", None)
        if finish_memory is not None:
            finish_memory()
        if cache is not None:
            cache.clear()
        if mix is not None:
            mix.clear()
        if relax is not None:
            relax.clear()
        video.close()
        if clean is not None:
            clean.close()


@contextlib.contextmanager
def _only_reading(state):
    """A finished chunk is read again for the cache: an adapter that writes the pictures itself has none to write here, and the modules that
    count or change a step leave this one alone."""
    was, state.dwd, state.reading = getattr(state, "dwd", False), False, True
    try:
        yield
    finally:
        state.dwd, state.reading = was, False


def _commit(env, cache, done, nxt, history, anchor, lat_h, lat_w, a_len, S, cond, lat_n=CHUNK_LATENTS, cf=CHUNK_FRAMES, sound="all", first_in=True, tail=0):
    """One forward over the blocks chunk `nxt` will see (laid as they are in an ordinary step), keeping every block's keys and values of those rows."""
    from backend.sampling import steppers
    ctx = env.ctx
    shapes = [torch.Size([1, 24, lat_n, lat_h, lat_w]), torch.Size([env.shapes[1][0], env.shapes[1][1], env.shapes[1][2], a_len])]
    steps = env.hooks.stepper()
    steps["step_before"], steps["step_after"] = steps["step_before"][:1], []          # the answer is thrown away: only the run's own step count follows it
    cache.capturing = True
    try:
        with ctx.memory.use(env.names["h3.dit"], working_bytes=S.denoise_working(shapes)), _only_reading(env.hooks.state):
            env.model.denoise(cond, shapes, env.seed + 104729 * nxt, torch.tensor([1.0, 0.0]), steppers.STEPPERS["euler"],
                              steps, ctx.device, state=env.hooks.state, run_hooks=env.hooks,
                              keyframes=history_blocks(done, nxt, history, anchor, cf, sound, first_in, tail), sampling=env.sample_values.get("sampling"),
                              learn=False)
    finally:
        cache.capturing = False


def window_sound(model, previous, current):
    """The wave of `current` (one chunk's audio latents), decoded with the chunk before it as context and cut to its own share, so the
    growing video's sound is made once per chunk instead of again from the start. The finished clip's sound is decoded whole."""
    if previous is None:
        return model.decode_sound(current)
    wave = model.decode_sound(torch.cat([previous, current], dim=-1))
    own = round(wave.shape[-1] * current.shape[-1] / (previous.shape[-1] + current.shape[-1]))
    return wave[..., -own:] if own else wave[..., :0]


def _moved(ctx):
    report = getattr(getattr(ctx, "memory", None), "report", None)
    return float(getattr(report, "load_seconds", 0.0) + getattr(report, "offload_seconds", 0.0)) if report is not None else 0.0


def _push(ctx, video, heard, rate, total, S, sent=None, wait=False):
    """The chunks made since the last push, as one small part of the video: the app joins the parts on its own computer. The part is
    encoded and handed over beside the next chunk's steps (`wait`: now, for the last one)."""
    if not hasattr(ctx, "partial") or not heard:
        return

    def send(data, frames):
        sha = ctx.partial(data, "video", frames, total, part=True)
        if sent is not None:
            sent.append(sha)
    video.send_later(send)
    if wait:
        video.wait()
