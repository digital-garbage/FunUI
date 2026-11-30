"""Server side of MiniMax H3: read the four model files, encode the prompt, denoise, decode.

Files are memory-mapped, so a model bigger than the machine's memory still runs (slowly):
the system keeps the parts in use and reads the rest again from disk.
"""

import contextlib
import io
import json
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict

import torch

from backend import weights
from backend.quant import install_quantized

from . import dit
from . import sampling as S

FPS = 24
AUDIO_LATENT_FPS = 40
MAX_SIDE = 2048
SAMPLING_KEYS = {"steps": int, "sampler": str, "schedule": str}


def frame_count(length: int) -> int:
    """Snap up to the model's 17k+5 frame grid (5, 22, 39, ... 124 ...)."""
    n = max(5, int(length))
    return n + (5 - n) % 17


def latent_shapes(width: int, height: int, length: int):
    frames = frame_count(length)
    lt = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    at = round(frames / FPS * AUDIO_LATENT_FPS)
    return frames, [torch.Size([1, 24, lt, height // 16, width // 16]), torch.Size([1, 32, 2, at])]


def _cast_and_load(model, sd):
    params = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    sd = {k: (v.to(params[k].dtype) if k in params and v.dtype != params[k].dtype else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True, assign=True)
    return model.eval()


def load_denoiser(path, dtype=torch.float32):
    sd = weights.mapped(path)
    _, meta = weights.header(path)
    cfg = dit.config_from_state_dict(sd, meta)
    if cfg is None or cfg.pop("image_model") != "minimax_h3":
        raise ValueError(f"{Path(path).name} is not a MiniMax H3 video and sound denoiser.")
    with torch.device("meta"):
        model = dit.MiniMaxH3Model(**cfg, dtype=dtype)
    return _cast_and_load(model, install_quantized(model, sd, device="meta"))


def load_text_encoder(path):
    from .text_encoder import build_text_encoder
    sd = weights.mapped(path)
    if "model.embed_tokens.weight" not in sd:
        raise ValueError(f"{Path(path).name} is not an H3 text encoder.")
    return build_text_encoder(sd)


def load_video_vae(path, dtype=torch.float32):
    from .vae import load_h3_vae
    _, meta = weights.header(path)
    return load_h3_vae(weights.mapped(path), meta, dtype=dtype)


def load_audio_vae(path):
    from .audio_vae import load_h3_audio_vae
    return load_h3_audio_vae(weights.mapped(path))


class H3:
    """The four parts. With `lazy_decoder` (a CPU server) the video decoder is read only for the
    decode and let go right after: it is the one part held as a working copy in memory rather
    than read from its file (about 10 GB in float32), and the text encoder and denoiser are
    file-backed, so the system can make room for it."""

    def __init__(self, files: Dict[str, Path], dtype=torch.float32, lazy_decoder=False):
        from .tokenizer import H3Tokenizer
        self.files = dict(files)
        self.vae_dtype = torch.float32 if lazy_decoder or dtype == torch.float32 else torch.float16
        self.text_encoder = load_text_encoder(files["text_encoder"])
        self.tokenizer = H3Tokenizer()
        self.denoiser = load_denoiser(files["denoiser"], dtype)
        self.video_vae = self.video_info = None
        if not lazy_decoder:
            self.video_vae, self.video_info = load_video_vae(files["video_vae"], self.vae_dtype)
        else:
            tensors, _ = weights.header(files["video_vae"])       # a cheap check now, the read comes later
            if not any(k.startswith(("decoder.", "blocks.0.scale1")) for k in tensors):
                raise ValueError(f"{Path(files['video_vae']).name} is not an H3 video decoder.")
        self.audio_vae = load_audio_vae(files["audio_vae"])
        self.sampling = S.ModelSamplingAV(shift=self.denoiser.sigma_shift_video, audio_shift=self.denoiser.sigma_shift_audio)

    def parts(self) -> Dict[str, torch.nn.Module]:
        parts = {"h3.text": self.text_encoder, "h3.dit": self.denoiser, "h3.audio": self.audio_vae}
        if self.video_vae is not None:
            parts["h3.vae"] = self.video_vae
        return parts

    def encode(self, prompt: str):
        with torch.no_grad():
            return self.text_encoder.encode(self.tokenizer, prompt)

    def denoise(self, cond, shapes, seed: int, sigmas: torch.Tensor, stepper, hooks, device):
        """Flow sampling of the packed video+audio latent; returns (video, audio) latents."""
        ms = self.sampling
        scale = ms.audio_scale
        gen = torch.manual_seed(seed)
        noise = [torch.randn(s, generator=gen) for s in shapes]          # as ComfyUI does for a video+audio latent
        noise_p, _ = S.pack_latents(noise)
        x = ms.noise_scaling(sigmas[:1], noise_p, torch.zeros_like(noise_p)).to(device)
        text = self.denoiser.preprocess_text_embeds(cond.embeds.to(device))
        payload = dit.make_payload(text_token_tags=cond.token_tags.to(device), seed=seed, audio_scale=scale)

        def denoise(xp, sigma):
            xv, xa = S.unpack_latents(xp, shapes)
            out, _ = S.pack_latents(self.denoiser(xv, xa, float(sigma.reshape(-1)[0]), text, payload,
                                                  sigma_shift_video=ms.shift, sigma_shift_audio=ms.audio_shift))
            return ms.calculate_denoised(sigma.reshape(-1)[:1], out, xp)

        with torch.no_grad():
            x = stepper(denoise, x, sigmas.to(device), hooks)
        v, a = S.unpack_latents(x.cpu(), shapes)
        return v, S.scale_audio(a, 1.0 / scale)

    def decode(self, video, audio):
        import gc
        from .vae import decode_latents
        vae, info = self.video_vae, self.video_info
        if vae is None:
            vae, info = load_video_vae(self.files["video_vae"], self.vae_dtype)
        try:
            with torch.no_grad():
                device = next(vae.parameters()).device
                frames = decode_latents(vae, info, video.to(device))
                sound = self.audio_vae.decode(audio.float().to(next(self.audio_vae.parameters()).device))[0].clamp(-1, 1)
        finally:
            if self.video_vae is None:
                del vae
                gc.collect()
        return frames.reshape(-1, *frames.shape[-3:]).cpu(), sound.cpu()


def sampling_settings(manifest) -> dict:
    from . import BASELINE
    from backend.sampling import schedules, steppers
    values = {k: BASELINE["defaults"][k] for k in SAMPLING_KEYS}
    given = dict(manifest.get("sampling") or {})
    unknown = sorted(set(given) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"MiniMax H3 has no sampling setting {unknown[0]!r}.")
    values.update(given)
    for key, kind in SAMPLING_KEYS.items():
        if isinstance(values[key], bool) or not isinstance(values[key], kind):
            raise ValueError(f"The sampling setting {key} has the wrong type.")
    if not 1 <= values["steps"] <= 200:
        raise ValueError("Steps must be between 1 and 200.")
    if values["sampler"] not in steppers.STEPPERS:
        raise ValueError(f"MiniMax H3 has no sampler {values['sampler']!r}.")
    if values["schedule"] not in schedules.SCHEDULES:
        raise ValueError(f"MiniMax H3 has no schedule {values['schedule']!r}.")
    return values


def run(manifest, ctx) -> dict:
    """The floor: prompt plus an empty video+audio latent, sampled, decoded, saved."""
    from backend.sampling import schedules, steppers
    size = manifest["size"]
    width, height = size["width"], size["height"]
    if width % 32 or height % 32 or not (64 <= width <= MAX_SIDE and 64 <= height <= MAX_SIDE):
        raise ValueError(f"MiniMax H3 sizes are multiples of 32 from 64 to {MAX_SIDE}; {width}x{height} is not.")
    length = size["length"]
    if not 5 <= length <= 3600:
        raise ValueError("The length must be between 5 and 3600 frames.")
    settings = sampling_settings(manifest)
    files = manifest["model"]["files"]
    shas = {part: files[part]["sha256"] for part in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    key = ("h3", tuple(sorted(shas.items())), str(ctx.dtype))
    hit = ctx.cache.get(key)
    if hit is None:
        dtype = torch.float32 if ctx.device.type == "cpu" else ctx.dtype
        model = H3({p: ctx.model_file(s) for p, s in shas.items()}, dtype=dtype, lazy_decoder=ctx.device.type == "cpu")
        names = ctx.cache.add(key, model, model.parts(), stream={"h3.dit": "blocks"})
    else:
        model, names = hit

    ctx.check_cancel()
    with ctx.memory.use(names["h3.text"]):
        cond = model.encode(manifest["inputs"]["prompt"])
    ctx.check_cancel()

    frames, shapes = latent_shapes(width, height, length)
    steps = settings["steps"]
    sigmas = schedules.SCHEDULES[settings["schedule"]](model.sampling, steps)

    def before(i, sigma, x):
        ctx.check_cancel()

    def after(i, x, denoised):
        if not torch.isfinite(denoised).all():
            raise FloatingPointError(f"The denoiser returned NaN or infinity at step {i + 1}.")
        ctx.progress(i + 1, steps)

    with ctx.memory.use(names["h3.dit"]):
        video, audio = model.denoise(cond, shapes, manifest["seed"], sigmas, steppers.STEPPERS[settings["sampler"]],
                                     {"step_before": [before], "step_after": [after]}, ctx.device)
    ctx.check_cancel()
    ctx.memory.release(names["h3.dit"])
    with contextlib.ExitStack() as stack:
        for part in ("h3.vae", "h3.audio"):
            if part in names:
                stack.enter_context(ctx.memory.use(names[part]))
        pictures, sound = model.decode(video, audio)
    if not (torch.isfinite(pictures).all() and torch.isfinite(sound).all()):
        raise FloatingPointError("The decoders returned NaN or infinity.")
    pictures = pictures[:frames]
    wav = wav_bytes(sound, model.audio_vae.sample_rate)
    return {"video": [ctx.save(mp4_bytes(pictures, wav, FPS, ctx.job_id), "video/mp4")],
            "audio": [ctx.save(wav, "audio/wav")]}


def wav_bytes(sound: torch.Tensor, rate: int) -> bytes:
    pcm = (sound.T.contiguous().cpu().numpy() * 32767.0).round().astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def mp4_bytes(pictures: torch.Tensor, wav: bytes, fps: int, job: str) -> bytes:
    """H.264 video with AAC sound through the system's ffmpeg; the job id goes in the comment tag."""
    import shutil
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Saving a video needs ffmpeg, which this server does not have.")
    frames = (pictures.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    n, h, w, _ = frames.shape
    with tempfile.TemporaryDirectory(prefix="funui-mp4-") as tmp:
        sound = Path(tmp) / "sound.wav"
        sound.write_bytes(wav)
        target = Path(tmp) / "out.mp4"
        cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-i", str(sound), "-map", "0:v", "-map", "1:a",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-c:a", "aac", "-b:a", "192k",
               "-shortest", "-metadata", f"comment=funui_job={job}", "-movflags", "+faststart", str(target)]
        proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError("ffmpeg could not write the video: " + proc.stderr.decode("utf-8", "replace")[-300:])
        return target.read_bytes()
