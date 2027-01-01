"""Server side of LTX 2.3 and 2.5: read the model files, encode the prompt, denoise video and sound together, decode.

Weights are memory-mapped and every layer casts them to what it computes in, so bf16, the scaled and int8 layouts of
released files, and plain fp32 all run without a converted copy.
"""

import io
import logging
import math
from pathlib import Path
from typing import Dict

import torch

from backend import attention, pictures, weights
from backend.hooks import UNSPLIT
from backend.quant import DRAFT_CALLS, draft_stage, install_quantized, ran_reset
from engine.models.h3.server import _place_lora_weights, _say, convert_weights, slow_weights, _speed_notes, timed
from shared.samplers import LTX_SAMPLERS, LTX_SCHEDULERS

from . import WEIGHTS, dit, sampling, upsampler
from .reader import Reader, Words, conditioning
from . import text_encoder as te
from .audio_vae import SoundDecoder
from .video_vae import VideoVAE, decode_tiled

log = logging.getLogger(__name__)
FPS = 24
MAX_SIDE = 4096
AUDIO_LATENTS_PER_SECOND = 25                    # 16000 Hz, a mel column per 160 samples, 4 columns per latent frame
START_COMPRESSION = {3: 33, 4: 18}              # x264 quality of the pictures by text encoder (Gemma 3: LTX 2.3, Gemma 4: 2.5): the model learned from video frames
SAMPLING_KEYS = {"steps": int, "cfg": (int, float), "sampler": str, "schedule": str}
TEXT_PRECISIONS = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
DIT, PROJECTION, VAE = "model.diffusion_model.", "text_embedding_projection.", "vae."
# Estimates of the room a part needs beyond its weights; the memory manager keeps as many blocks on the card as still fit.
TEXT_WORKING = 2 << 30
WORKING_BASE, WORKING_PER_TOKEN = 1 << 30, 160 << 10


def frame_count(length: int) -> int:
    """Up to the model's 8k+1 frame grid."""
    return (max(1, int(length)) + 6) // 8 * 8 + 1


def _has(path, key: str) -> bool:
    tensors, _ = weights.header(path)
    return key in tensors


def projection_file(files: Dict[str, Path]) -> Path:
    """The picked projection file; else the encoder or the denoiser file, when it carries the projection."""
    key = PROJECTION + "video_aggregate_embed.weight"
    if files.get("text_projection"):
        if not _has(files["text_projection"], key):
            raise ValueError(f"{Path(files['text_projection']).name} is not an LTX text projection file.")
        return files["text_projection"]
    for part in ("text_encoder", "denoiser"):
        if _has(files[part], key):
            return files[part]
    raise ValueError("Neither the text encoder file nor the denoiser file carries the LTX text projection. "
                     "Pick the text projection file in Settings > Models & Pipeline.")


def _assign(model, state, what: str, path):
    try:
        model.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as exc:
        raise ValueError(f"{Path(path).name} does not fit as the {what}: {str(exc)[:300]}") from None
    return model.eval().requires_grad_(False)


def _config(path, *keys):
    import json
    _, meta = weights.header(path)
    found = json.loads((meta or {}).get("config") or "{}")
    if any(k not in found for k in keys):
        raise ValueError(f"{Path(path).name} does not describe itself (no {' or '.join(keys)} settings in its header).")
    return found


def load_denoiser(path):
    tensors, meta = weights.header(path)
    prefix = DIT if any(k.startswith(DIT) for k in tensors) else ""
    sd = weights.mapped(path, prefix, packed=True)
    sd = {k: v for k, v in sd.items() if not k.startswith((PROJECTION, VAE, "audio_vae.", "vocoder.")) and not k.endswith(".comfy_attention.config")}
    from backend import gguf_weights
    config = dit.config_from_state_dict(gguf_weights.logical_view(sd), meta)
    if config is None:
        raise ValueError(f"{Path(path).name} is not an LTX video and sound denoiser.")
    with torch.device("meta"):
        model = dit.LTXAVModel(**config)
    return _assign(model, install_quantized(model, sd, device="meta"), "LTX denoiser", path)


def load_text_encoder(path):
    """(Gemma, tokenizer)."""
    sd = weights.mapped(path)
    carried = {3: sd.pop("spiece_model", None), 4: sd.pop("tokenizer_json", None)}
    name = Path(path).name
    if "model.embed_tokens.weight" not in sd:
        raise ValueError(f"{name} is not a Gemma text encoder file.")
    sd = {k: v for k, v in sd.items() if k.startswith("model.")}
    config = te.config_from_state_dict(sd)
    packed = carried[config.version]
    if packed is None:
        raise ValueError(f"{name} has no tokenizer inside; LTX needs the Gemma {config.version} file that carries it.")
    with torch.device("meta"):
        model = te.Gemma(config)
    model = _assign(model, install_quantized(model, sd, device="meta", full_precision=True), "text encoder", path)
    tokenizer = te.Tokenizer if config.version == 3 else te.JsonTokenizer
    return model, tokenizer(packed.numpy().tobytes())


def check_reader(denoiser_path, version: int) -> None:
    """Both Gemmas give states of the same size, so a wrong pair would load and paint nonsense."""
    _, meta = weights.header(denoiser_path)
    model = str((meta or {}).get("model_version") or "")
    if not model.startswith("2."):
        return                                               # a converted file that does not say which it is
    wanted = 4 if model >= "2.5" else 3
    if version != wanted:
        raise ValueError(f"{Path(denoiser_path).name} is LTX {model}, which reads Gemma {wanted}; "
                         f"the picked text encoder is Gemma {version}. Pick the matching one in Settings > Models & Pipeline.")


def load_projection(path, width_in: int, hidden: int):
    sd = weights.mapped(path, PROJECTION)
    video, audio = (sd[f"{n}_aggregate_embed.weight"].shape[0] for n in ("video", "audio"))
    with torch.device("meta"):
        model = te.TextProjection(width_in, video, audio, hidden_size=hidden)
    return _assign(model, install_quantized(model, sd, device="meta", full_precision=True), "text projection", path)


def load_video_vae(path, dtype):
    tensors, _ = weights.header(path)
    prefix = VAE if any(k.startswith(VAE) for k in tensors) else ""
    sd = weights.mapped(path, prefix)
    with torch.device("meta"):
        model = VideoVAE(_config(path, "vae")["vae"])
    wanted = set(model.state_dict())
    sd = {k: v.to(dtype) if v.is_floating_point() and v.dtype != dtype else v for k, v in sd.items() if k in wanted}
    return _assign(model, sd, "video VAE", path)


def load_audio_vae(path):
    config = _config(path, "audio_vae", "vocoder")
    with torch.device("meta"):
        model = SoundDecoder(config["audio_vae"], config["vocoder"])
    wanted = set(model.state_dict())
    sd = {}
    for prefix in ("audio_vae.", "vocoder."):
        for k, v in weights.mapped(path, prefix).items():
            if prefix + k in wanted:
                sd[prefix + k] = v.float() if v.is_floating_point() else v          # the vocoder wants full precision
    return _assign(model, sd, "audio VAE", path)


class LTX:
    family = "ltx"

    def __init__(self, files: Dict[str, Path], dtype=torch.float32, check=lambda: None, weights: str = "stored", device=None):
        """`check` runs between the parts and raises when the run was stopped."""
        projection = projection_file(files)                      # said before anything big is read
        self.text_encoder, self.tokenizer = load_text_encoder(files["text_encoder"])
        check()
        c = self.text_encoder.config
        check_reader(files["denoiser"], c.version)
        self.projection = load_projection(projection, c.hidden_size * (c.num_hidden_layers + 1), c.hidden_size)
        self.denoiser = load_denoiser(files["denoiser"])
        check()
        self.weights_note = convert_weights(self.denoiser, weights, device)
        check()
        self.video_vae = load_video_vae(files["video_vae"], dtype)
        self.audio_vae = load_audio_vae(files["audio_vae"])
        self.dtype = dtype

    def parts(self) -> Dict[str, torch.nn.Module]:
        return {"ltx.text": self.text_encoder, "ltx.projection": self.projection, "ltx.dit": self.denoiser,
                "ltx.vae": self.video_vae, "ltx.audio": self.audio_vae}

    def components(self) -> Dict[str, torch.nn.Module]:
        """The parts a feature module may aim at, by their role, named as their files name their weights."""
        return {"denoiser": self.denoiser, "text_encoder": self.text_encoder}

    @torch.no_grad()
    def encode(self, text: str, precision: str = "fp32") -> torch.Tensor:
        """The prompt as the states the denoiser's own text reader takes, [1, L, video + audio width], on the CPU."""
        return te.encode(self.text_encoder, self.projection, self.tokenizer(text), TEXT_PRECISIONS[precision]).float().cpu()


def sampling_settings(manifest) -> dict:
    from shared import samplers as names
    from backend.sampling import schedules, steppers
    from . import BASELINE
    values = {k: BASELINE["defaults"][k] for k in SAMPLING_KEYS}
    given = dict(manifest.get("sampling") or {})
    unknown = sorted(set(given) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"LTX has no sampling setting {unknown[0]!r}.")
    values.update(given)
    for key, kind in SAMPLING_KEYS.items():
        if isinstance(values[key], bool) or not isinstance(values[key], kind):
            raise ValueError(f"The sampling setting {key} has the wrong type.")
    if not 1 <= values["steps"] <= 200:
        raise ValueError("Steps must be between 1 and 200.")
    if not 0.0 <= float(values["cfg"]) <= 30.0:
        raise ValueError("CFG must be between 0 and 30.")
    if values["sampler"] not in LTX_SAMPLERS or values["sampler"] not in steppers.STEPPERS:
        raise ValueError(f"LTX has no sampler {values['sampler']!r}.")
    if values["schedule"] not in names.LTX_SCHEDULERS or values["schedule"] not in schedules.SCHEDULES:
        raise ValueError(f"LTX has no schedule {values['schedule']!r}.")
    return values


def compressed(image: torch.Tensor, crf: int) -> torch.Tensor:
    """A picture [1, H, W, 3] in 0..1 after one round through x264, as LTX's own picture input does it."""
    import av
    frame = (image[0] * 255.0).round().to(torch.uint8).numpy()
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=1, options={"crf": str(crf), "preset": "veryfast"})
        stream.height, stream.width = frame.shape[:2]
        stream.pix_fmt = "yuv420p"
        out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv420p")))
        out.mux(stream.encode())
    buffer.seek(0)
    with av.open(buffer) as back:
        decoded = next(back.decode(video=0)).to_ndarray(format="rgb24")
    return torch.from_numpy(decoded.copy()).float().unsqueeze(0) / 255.0


def _picture(item, name, ctx, width: int, height: int):
    path = ctx.assets.path(item["sha256"])
    w, h = pictures.size(path)
    if abs(w * height / (h * width) - 1) > 0.05:
        ctx.note("Pictures", f"the {name} is {w}x{h} and the clip {width}x{height}: it was stretched to fit")
    return path


def _start_picture(manifest, ctx, width: int, height: int):
    media = (manifest.get("inputs") or {}).get("media") or {}
    return next((_picture(item, "first frame", ctx, width, height) for item in (media.get("source_image") or [])[:1]), None)


def _guide_pictures(manifest, ctx, width: int, height: int, frames: int) -> list:
    """The pictures the clip passes through and the one it ends on: [(path, pixel frame, strength)], in order of time."""
    media = (manifest.get("inputs") or {}).get("media") or {}
    out = []
    for role in sorted(r for r in media if r.startswith("guide_")):
        for item in media[role][:1]:
            at, strength = item.get("at", 0.0), item.get("strength", 1.0)
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (at, strength)) \
                    or at < 0 or not 0 < strength <= 1:
                raise ValueError("A guide frame needs a time from 0 seconds up and a strength above 0 and up to 1.")
            frame = round(at * FPS)
            if frame > frames - 1:
                ctx.note("Guide frames", f"the guide frame at {at:g} s lies past the end of this {frames / FPS:.2f} s clip and was not used")
                continue
            out.append((_picture(item, f"guide frame at {at:g} s", ctx, width, height), frame, float(strength)))
    for item in (media.get("last_image") or [])[:1]:
        path = _picture(item, "last frame", ctx, width, height)
        if frames > 1:
            out.append((path, frames - 1, 1.0))
        else:
            ctx.note("LTX", "The last frame was not used: the clip is one frame long.")
    out.sort(key=lambda g: g[1])
    if out:
        ctx.note("Guide frames", "pinned at " + ", ".join(f"{frame / FPS:.2f} s ({strength:g})" for _p, frame, strength in out))
    return out


def _decode_tile(latent, device, bytes_per_pixel) -> tuple:
    """The latent tile (frames, rows, columns) that the card has room to decode, or None for all at once."""
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()                  # what sampling left in PyTorch's cache is room too, though the card counts it as used
    free, _total = torch.cuda.mem_get_info(device)
    return _fit_tile(latent.shape[2:], free * 0.8, bytes_per_pixel * latent.element_size() / 2)


def _fit_tile(sizes, room, bytes_per_pixel) -> tuple:
    """The biggest tile of a latent of `sizes` that decodes within `room` bytes (None: all of it does). Every cut costs time, because
    neighbouring tiles overlap, so one axis is shortened a step at a time and no further than needed."""
    def need(x):
        return (8 * x[0] - 7) * x[1] * x[2] * 1024 * bytes_per_pixel

    tile = list(sizes)
    if need(tile) <= room:
        return None
    floor = [min(s, f) for s, f in zip(sizes, (6, 8, 8))]
    while need(tile) > room and tile != floor:
        axis = max((a for a in range(3) if tile[a] > floor[a]), key=lambda a: tile[a] / floor[a])
        tile[axis] -= 1
    return tuple(tile)


def _decode_video(vae, latent, device, check, note) -> torch.Tensor:
    """The pictures, decoded whole when the card has room and in overlapping pieces when not."""
    tile = _decode_tile(latent, device, vae.decode_bytes_per_pixel(latent))
    if tile is None:
        try:
            return _frames(vae.decode(latent))
        except torch.OutOfMemoryError:
            note("the card ran out of room decoding the video in one piece: decoding it in pieces")
        torch.cuda.empty_cache()              # outside the handler, so the failed try's tensors are gone
        tile = tuple(min(s, t) for s, t in zip(latent.shape[2:], (10, 16, 16)))
    else:
        note(f"not enough room to decode the video in one piece: decoded in pieces of latent {'x'.join(map(str, tile))}")
    return _frames(decode_tiled(vae, latent, tile=tile, check=check))


def _frames(decoded) -> torch.Tensor:
    """What a VAE made, [1, 3, F, H, W] in -1..1, as pictures [F, H, W, 3] in 0..1 on the CPU. The work is done where the video is,
    a few frames at a time, so neither side holds a second copy."""
    _, c, f, h, w = decoded.shape
    out = torch.empty(f, h, w, c)
    step = max(1, (1 << 24) // (h * w))
    for i in range(0, f, step):
        part = ((decoded[0, :, i:i + step].float().movedim(0, -1) + 1) / 2).contiguous()
        if not torch.isfinite(part).all():
            raise FloatingPointError("The video decoder returned NaN or infinity.")
        out[i:i + step].copy_(part.clamp_(0, 1))
    return out


def pack(video, audio):
    """Both latents as one row of numbers, which is what the samplers step."""
    return torch.cat((video.reshape(video.shape[0], 1, -1), audio.reshape(audio.shape[0], 1, -1)), dim=-1)


def _plan(stages, sigmas, video_shape, settings, ms, ctx):
    """What Two stages asks of this run: {first, second, grid}, or None for one pass."""
    if stages is None:
        return None
    if stages.scheduler2 and stages.scheduler2 not in LTX_SCHEDULERS:      # picked for another model
        ctx.note("Two stages", f"LTX has no scheduler {stages.scheduler2!r}: the first stage's is used")
        stages.scheduler2 = ""
    plan = stages.plan(sigmas, video_shape[-2], video_shape[-1], ms, frames=video_shape[2])
    if isinstance(plan, str):
        ctx.note("Two stages", f"not used this time: {plan}")
        return None
    if stages.sampler2 and stages.sampler2 not in LTX_SAMPLERS:
        ctx.note("Two stages", f"LTX has no sampler {stages.sampler2!r}: the full size uses the run's own")
        stages.sampler2 = ""
    return plan


def _two_stages(plan, stages, run_stage, stage_to, step_hooks, noise, start, small_start, video_shape, sampler, ms, seed, device, ctx):
    """The first steps on a smaller picture, its guess enlarged, the last steps at the full size."""
    first, second, (h1, w1) = plan["first"], plan["second"], plan["grid"]
    h, w = video_shape[-2:]
    small = torch.Size([*video_shape[:3], h1, w1])
    n1, total = len(first) - 1, len(first) - 1 + len(second) - 1
    ctx.note("Two stages", f"first {n1} step(s) at latent {h1}x{w1} instead of {h}x{w}, then {len(second) - 1} at the full size")
    seen = {}

    def keep(i, x, denoised):
        seen["x0"] = denoised

    hooks1 = {**step_hooks, "stage": (0, total, False), "step_after": list(step_hooks["step_after"]) + [keep]}
    drawn = pack(noise[0][:, :, :, :h1, :w1].contiguous(), noise[1])      # a crop of the full noise: a resize would smooth it
    x = ms.noise_scaling(first[:1], drawn, torch.zeros_like(drawn)).to(device)
    stage_to(1)
    try:
        video, audio = run_stage(small, x, first, sampler, hooks1, small_start)
        if "x0" not in seen:
            raise RuntimeError("The first stage gave no clean guess to hand over.")
        if stages.spectral and float(first[-1]) > 0:
            # SPEED's hand-over: the noisy state itself grows, and the full size starts at the matching higher noise level
            from engine.modules.two_stage import c2s
            gen = torch.Generator().manual_seed(seed + 7919)
            at = float(first[-1])
            grown, at_new = c2s.expand(video.float().cpu(), (video_shape[2], h, w), at, gen)
            x = pack(grown, c2s.renoise(audio.float().cpu(), at, at_new, gen)).to(device)
            second = second.clone()
            second[0] = at_new
            ctx.note("Two stages", f"spectral hand-over at noise level {at:.3f}: the full size starts at {at_new:.3f}")
        else:
            guess = seen.pop("x0").float().cpu()
            cut = small[1:].numel()
            enlarged = stages.enlarge(guess[:, :, :cut].reshape(guess.shape[0], *small[1:]), h, w)
            if start is not None:
                enlarged = enlarged.clone()
                enlarged[:, :, :1] = start
            handed = pack(enlarged.float(), guess[:, :, cut:].reshape(guess.shape[0], *noise[1].shape[1:]))
            x = ms.noise_scaling(second[:1], pack(*noise), handed).to(device)

        def shift(fns):
            return [(lambda f: (lambda i, *a: f(i + n1, *a)))(f) for f in fns]

        hooks2 = {**step_hooks, "stage": (n1, total, True),
                  "step_before": shift(step_hooks["step_before"]), "step_after": shift(step_hooks["step_after"])}
        stage_to(2)
        return run_stage(video_shape, x, second, stages.sampler2 or sampler, hooks2, start)
    finally:
        stage_to(None)


def run(manifest, ctx) -> dict:
    return timed(_run, manifest, ctx)


def _run(manifest, ctx) -> dict:
    """Prompt (and a first picture) to a video with sound. Returns {"video": [sha256]}.

    `ctx` is the server's job context: `memory`, `model_file(sha256)`, `assets`, `device`, `dtype`, `job_id`,
    `progress(done, total)`, `check_cancel()`, `save(bytes, kind)`, `cache`, `hooks`, `join()` and `note()`.
    """
    from backend.sampling import guidance, schedules, steppers
    from engine.models.h3.server import mp4_bytes, wav_bytes

    size = manifest["size"]
    width, height, length = size["width"], size["height"], size.get("length", 121)
    if width % 32 or height % 32 or not (64 <= width <= MAX_SIDE and 64 <= height <= MAX_SIDE):
        raise ValueError(f"LTX sizes are multiples of 32 from 64 to {MAX_SIDE}; {width}x{height} is not.")
    if not isinstance(length, int) or isinstance(length, bool) or not 1 <= length <= 3600:
        raise ValueError("LTX makes 1 to 3600 frames.")
    settings = sampling_settings(manifest)
    precision = manifest["model"].get("text_precision") or "fp32"
    if precision not in TEXT_PRECISIONS:
        raise ValueError("The text precision is fp32, bf16 or fp16.")
    chosen = {part: entry["sha256"] for part, entry in manifest["model"]["files"].items()}
    files = {part: ctx.model_file(sha) for part, sha in chosen.items()}
    weights_format = manifest["model"].get("weights", "stored")
    if weights_format not in ("stored", *WEIGHTS):
        raise ValueError(f"LTX weights are {' or '.join(('stored', *WEIGHTS))}; {weights_format!r} is not one of them.")
    for line in slow_weights(weights_format, ctx.device):
        ctx.note("LTX", line)
    key = ("ltx", tuple(sorted(chosen.items())), str(ctx.dtype), weights_format)
    hit = ctx.cache.get(key)
    if hit is None:
        _say(ctx, "loading the model", compact=f"Loading the model ({weights_format} weights)")
        model = LTX(files, dtype=ctx.dtype, check=ctx.check_cancel, weights=weights_format, device=ctx.device)
        if model.weights_note:
            ctx.note("LTX", model.weights_note)
        names = ctx.cache.add(key, model, model.parts(), stream={"ltx.dit": "transformer_blocks", "ltx.text": "model.layers"})
    else:
        model, names = hit
    hooks = ctx.hooks
    _say(ctx, "preparing")
    ctx.join("load", model=model)
    ctx.check_cancel()

    frames = frame_count(length)
    if frames != length:
        ctx.note("Length", f"LTX makes {frames} frames where {length} were asked: its clips are 9, 17, 25 ... frames long (steps of 8)")
    inputs = manifest["inputs"]
    prepared = {"prompt": inputs["prompt"], "width": width, "height": height, "frames": frames,
                "media": inputs.get("media") or {}}                               # the prompt enhancer may rewrite the prompt here
    ctx.join("prepare", model=model, values=prepared)
    cfg = float(settings["cfg"])
    negative = str(inputs.get("negative") or "")
    _say(ctx, "encoding the prompt", compact="Encoding prompt")
    with ctx.memory.use(names["ltx.text"], working_bytes=TEXT_WORKING), ctx.memory.use(names["ltx.projection"]):
        cond = model.encode(prepared["prompt"], precision)
        uncond = model.encode(negative, precision) if cfg != 1.0 else None
    ctx.check_cancel()

    picture_path = _start_picture(manifest, ctx, width, height)
    video_shape = torch.Size([1, 128, (frames - 1) // 8 + 1, height // 32, width // 32])
    audio_shape = torch.Size([1, 8, max(1, round(frames / FPS * AUDIO_LATENTS_PER_SECOND)), 16])
    shapes = [video_shape, audio_shape]
    guide_paths = _guide_pictures(manifest, ctx, width, height, frames)
    crf = START_COMPRESSION[model.text_encoder.config.version]

    def latents_of(paths, w, h):
        """The pictures at a size, each as the video model stores one frame."""
        out = []
        with ctx.memory.use(names["ltx.vae"]):
            for path in paths:
                ctx.check_cancel()
                pixels = compressed(pictures.load(path, w, h), crf).movedim(-1, 1).unsqueeze(2) * 2 - 1
                out.append(model.video_vae.encode(pixels.to(ctx.device, ctx.dtype)).float().cpu())
        return out

    def pinned(w, h):
        """(the start picture, the guides) at a size. A guide held loosely carries noise of its own, the same at every step."""
        if picture_path is None and not guide_paths:
            return None, []
        got = latents_of(([picture_path] if picture_path else []) + [g[0] for g in guide_paths], w, h)
        first = got.pop(0) if picture_path else None
        gen = torch.Generator(device="cpu").manual_seed(manifest["seed"] + 104729)
        return first, [(z, torch.randn(z.shape, generator=gen), frame, 1.0 - strength) for z, (_p, frame, strength) in zip(got, guide_paths)]

    start, guides = pinned(width, height)
    generator = torch.Generator(device="cpu").manual_seed(manifest["seed"])
    noise = [torch.randn(shape, generator=generator, dtype=torch.float32) for shape in shapes]
    clean = [torch.zeros(shape) for shape in shapes]
    if start is not None:
        clean[0][:, :, :1] = start

    def pack(video, audio):
        return torch.cat((video.reshape(video.shape[0], 1, -1), audio.reshape(audio.shape[0], 1, -1)), dim=-1)

    ms = sampling.LTXSampling(tokens=video_shape[2:].numel())
    sigmas = hooks.schedule(schedules.SCHEDULES[settings["schedule"]](ms, settings["steps"]))
    hooks.state.steps = steps = len(sigmas) - 1
    def reader(work):
        """work(text reader, tokenizer) with Gemma and its projection on the card."""
        if not hasattr(model, "idea_reader"):
            model.idea_reader = Reader(model.text_encoder, model.projection, te.BOS)
        with ctx.memory.use(names["ltx.text"], working_bytes=TEXT_WORKING), ctx.memory.use(names["ltx.projection"]), torch.no_grad():
            return work(model.idea_reader, Words(model.tokenizer))

    def encode(text):
        with ctx.memory.use(names["ltx.text"], working_bytes=TEXT_WORKING), ctx.memory.use(names["ltx.projection"]):
            return conditioning(model.encode(text, precision))

    def negative_words():
        """(embeds, token tags) of the negative prompt, or None without one; read when a module asks."""
        if not negative.strip():
            return None
        got = encode(negative) if uncond is None else conditioning(uncond)
        return got.embeds, got.token_tags

    words = conditioning(cond)
    values = {"stages": None, "finishes": ("sampling",), "reader": reader, "encode": encode, "spoken": prepared["prompt"],
              "prompt": words.embeds, "text_tags": words.token_tags, "negative": negative_words, "sampling_manifest": manifest,
              "sound_layers": True, "picture_width": model.denoiser.inner_dim,
              "load_upscaler": ("ltx", lambda path: upsampler.load(path, model.video_vae.per_channel_statistics, ctx.dtype))}
    ctx.join("sample", model=model, values=values)
    cond = values.get("steered_prompt", cond)                  # a module may have added to the words, or put others in their place
    if cfg == 1.0 and negative.strip() and not hooks.text_edits:
        ctx.note("LTX", "The negative prompt was not used: it needs a CFG other than 1.")
    plan = _plan(values["stages"], sigmas, video_shape, settings, ms, ctx)
    if plan:
        hooks.state.steps = steps = len(plan["first"]) - 1 + len(plan["second"]) - 1

    extra = {}
    provider = getattr(hooks.state, "attention", attention.SDPA)
    if hooks.has("attention") or provider != attention.SDPA:
        extra["attend"] = hooks.wrap("attention", attention.function(provider))

    working = WORKING_BASE + (video_shape[2] + len(guides)) * video_shape[3:].numel() * WORKING_PER_TOKEN
    small_start, small_guides = None, []
    if plan:                                                      # the small first stage keeps small copies of the pictures
        h1, w1 = plan["grid"]
        small_start, small_guides = pinned(w1 * 32, h1 * 32)

    _say(ctx, "bringing the model to the card")
    # LoRAs asked to be merged are folded into int8 weights here (and taken out again for a run with other ones)
    _place_lora_weights(ctx, key, names["ltx.dit"], model.__dict__.setdefault("merge_state", {}))
    with ctx.memory.use(names["ltx.dit"], working_bytes=working):
        _say(ctx, f"sampling {steps} steps", compact=f"Sampling {steps} steps")
        device, dtype = ctx.device, ctx.dtype
        read = lambda states: model.denoiser.preprocess_text_embeds(states.to(device, dtype))
        def edited(states):                                    # what modules do to the words, before the denoiser's text blocks
            for edit in hooks.text_edits:
                states = edit(states)
            if hooks.interpret is not None:
                states = hooks.interpret(states, True)
            return read(states)

        context = edited(cond)
        other = None if uncond is None else read(uncond)

        def before(i, sigma, x):
            ctx.check_cancel()

        def after(i, x, denoised):
            if not torch.isfinite(denoised).all():
                raise FloatingPointError(f"The denoiser returned NaN or infinity at step {i + 1}.")
            ctx.progress(i + 1, steps)

        step_hooks = hooks.stepper(before, after, sampling=ms, seed=manifest["seed"])
        drafted = DRAFT_CALLS[0]
        ran_reset()

        def run_stage(shape, x, sig, sampler, stage_hooks, first_frame):
            """One pass of the sampler over the packed latent x, the picture at `shape`, the first frame held at `first_frame`."""
            small = tuple(shape) != tuple(video_shape)
            cut = shape[1:].numel()

            def unpack(x):
                return (x[:, :, :cut].reshape(x.shape[0], *shape[1:]), x[:, :, cut:].reshape(x.shape[0], *audio_shape[1:]))

            held, passes = None, [(z.to(device), n.to(device), frame, loose) for z, n, frame, loose in (small_guides if small else guides)]
            if first_frame is not None:
                mask = torch.ones(1, 1, *shape[2:])
                mask[:, :, :1] = 0.0
                clean = torch.zeros(shape)
                clean[:, :, :1] = first_frame
                held = (mask.to(device), clean.to(device))

            def model_call(x, sigma, words):
                if not hooks.state.negative and hooks.text_switch is not None:                  # another whole text for this step
                    another = hooks.text_switch(hooks.state.step, hooks.state.steps, cond)
                    if another is not None:
                        words = edited(another[0])
                if not hooks.state.negative and hooks.text_more is not None:                    # the prompt with rows behind it, for this call
                    more = hooks.text_more(cond)
                    if more is not None:
                        words = edited(more[0])
                video, audio = unpack(x)
                if held is not None:                              # the start picture stays what it is, at noise level zero
                    video = video * held[0] + held[1] * (1 - held[0])
                riding = [(z if not loose else torch.lerp(z, n, float(sigma.reshape(-1)[0]) * loose), frame, loose) for z, n, frame, loose in passes]
                moved, adapt = video, hooks.motion_adapter
                if adapt is not None:                             # the model is shown a clip that moves a little differently
                    moved = adapt(video, 0 if held is None else 1)
                    extra["block"] = [adapt.around]
                velocity = model.denoiser(moved.to(dtype), audio.to(dtype), sigma, words, frame_rate=FPS, guides=riding,
                                          denoise_mask=None if held is None else held[0].expand(x.shape[0], -1, -1, -1, -1), **extra)
                out = ms.calculate_denoised(sigma, pack(*(v.float() for v in velocity)), pack(video, audio).float())
                if held is not None:
                    video, audio = unpack(out)
                    out = pack(video * held[0] + held[1] * (1 - held[0]), audio)
                if adapt is not None:
                    adapt.prediction(unpack(out)[0])
                return out

            denoise = guidance.cfg(hooks.wrap("model_call", model_call), context, other, cfg, hooks=hooks.guidance(),
                                   together=False, state=hooks.state)                # one side at a time: two video latents at once cost more room than time
            stage_hooks["video_of"] = lambda packed: (unpack(packed)[0], lambda v: pack(v, unpack(packed)[1]))
            hooks.state.video_of = stage_hooks["video_of"]
            with torch.no_grad(), draft_stage(small and getattr(model.denoiser, "fp4_draft", False)):
                x = hooks.wrap("loop", steppers.STEPPERS[sampler])(denoise, x, sig.to(device), stage_hooks)
            return unpack(x)

        def stage_to(n):                                          # a LoRA set for one stage rides only while that stage runs
            additions = getattr(hooks, "additions", None)
            if additions is not None:
                additions.current = n

        if plan is None:
            x = ms.noise_scaling(sigmas[:1], pack(*noise), pack(*clean)).to(device)
            stage_to(UNSPLIT)
            try:
                video, audio = run_stage(video_shape, x, sigmas, settings["sampler"],
                                         {**step_hooks, "stage": (0, steps, True)}, start)
            finally:
                stage_to(None)
        else:
            video, audio = _two_stages(plan, values["stages"], run_stage, stage_to, step_hooks, noise, start, small_start,
                                       video_shape, settings["sampler"], ms, manifest["seed"], device, ctx)
        video, audio = video.cpu(), audio.cpu()
    if start is not None:
        video[:, :, :1] = start
    ctx.check_cancel()
    ctx.memory.release(names["ltx.dit"])
    _speed_notes(ctx, "LTX", weights_format, drafted)

    ctx.join("decode", model=model)
    _say(ctx, "decoding the picture", compact="Decoding video and audio")
    with ctx.memory.use(names["ltx.vae"]):
        latent = video.to(ctx.device, ctx.dtype)
        with torch.no_grad():
            frames_out = _decode_video(model.video_vae, latent, ctx.device, ctx.check_cancel, lambda text: ctx.note("LTX", text))
    if getattr(model.video_vae.decoder, "slow_because", ""):
        ctx.note("LTX", f"the fast video decoder did not run on this card, the plain one did ({model.video_vae.decoder.slow_because})")
    _say(ctx, "decoding the sound")
    with ctx.memory.use(names["ltx.audio"]):
        with torch.no_grad():
            sound = model.audio_vae(audio.to(ctx.device))[0].float().clamp(-1, 1).cpu()
    if not torch.isfinite(sound).all():
        raise FloatingPointError("The sound decoder returned NaN or infinity.")
    rate = model.audio_vae.sample_rate
    wanted = round(frames_out.shape[0] / FPS * rate)                       # the sound ends with the picture
    sound = torch.nn.functional.pad(sound[..., :wanted], (0, max(0, wanted - sound.shape[-1])))

    station = {"pictures": frames_out, "fps": FPS, "sound": sound, "sample_rate": rate, "encode": None}
    if manifest.get("keep_clean"):
        def keep(frames_now):
            data = mp4_bytes(frames_now, wav_bytes(station["sound"], station["sample_rate"]), station["fps"], ctx.job_id,
                             encode={"encoder": "auto"})
            station["clean"] = ctx.save(data, "video/mp4")
        station["keep_clean"] = keep
    _say(ctx, "finishing the picture")
    ctx.join("post", model=model, values=station)
    ctx.join("save", model=model)
    _say(ctx, "saving the video", compact="Saving video")
    wav = wav_bytes(station["sound"], rate)
    ctx.save(wav, "audio/wav")                                              # kept even if the video cannot be written
    options = {"encode": station.get("encode") or {"encoder": "auto"}, "note": lambda t: ctx.note("Save", t)}      # no save module: the setting's own default
    data = getattr(ctx, "when_room", lambda make: make())(
        lambda: mp4_bytes(station["pictures"], wav, station["fps"], ctx.job_id, **options))
    return {"video": [ctx.save(data, "video/mp4")], **({"clean": [station["clean"]]} if station.get("clean") else {})}
