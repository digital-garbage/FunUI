"""What LoRA training needs to know about MiniMax H3: how to read a picture or clip into its latents, how a caption becomes conditioning, and one training step.

H3 learns picture and sound together: a clip's video latent and its sound latent are noised on one schedule and the denoiser answers
for both (a picture, or a clip with no sound, is paired with silence). The latents live on a frame grid of 17 x n + 5 frames at 24 a second.
A step noises one item at a level between 0.05 and 1, asks the denoiser for the clean latents and weighs the error by 1 / level squared,
which is the velocity loss that musubi-tuner trains on. The LoRA goes on the attention and feed-forward projections of the 50 DiT blocks.

Ported from v5's training adapter (which repaired ComfyUI's trainer for H3); here the model is this backend's own and needs no repair
beyond `dit.differentiable()`, which writes into nothing a backward pass needs.
"""

from __future__ import annotations

import contextlib
import math

import torch

from . import dit
from . import sampling as S
from .server import AUDIO_LATENT_FPS, FPS, H3, TEXT_PRECISIONS, TEXT_WORKING, denoise_working, frame_count

NAME = "MiniMax H3"
ALGORITHMS = ("LoRA", "LoHa", "LoKr", "OFT")
STEP = 32                            # sides are multiples of 32
BATCH_LIMIT = 1                      # one item a step: picture and sound together are big
LORA_LAYERS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
LEVEL_FLOOR = 0.05                   # the noise level is kept off the very end, where the 1 / level squared weight explodes
SOUND_RATE = 32000
SOUND_PER_LATENT = SOUND_RATE // AUDIO_LATENT_FPS      # 800 samples


def frames_for(n: int) -> int:
    return frame_count(max(5, int(n)))


def fit_frames(available: int) -> int:
    """The longest 17k+5 run that fits in `available` frames, 0 when none does."""
    return 17 * ((int(available) - 5) // 17) + 5 if available >= 5 else 0


def lora_targets(denoiser):
    """[(name, module)] of the layers a LoRA goes on, named as in the model file (blocks.N.attn.qkv_proj ...)."""
    return [(f"blocks.{i}.{layer}", block.get_submodule(layer)) for i, block in enumerate(denoiser.blocks) for layer in LORA_LAYERS]


def shapes_for(width: int, height: int, frames: int):
    lt = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    at = round(frames / FPS * AUDIO_LATENT_FPS)
    return torch.Size([1, 24, lt, height // 16, width // 16]), torch.Size([1, 32, 2, at])


def sound_of(path, kind: str, frames: int, media, start_seconds: float = 0.0, fps: float = FPS):
    """[1, 2, samples] at 32 kHz, exactly the length `frames` of picture need: the clip's own sound from `start_seconds` on, else silence.
    Pictures taken at another rate than the model's run faster or slower than life: the sound of the same stretch of the clip runs as fast."""
    samples = round(frames / FPS * AUDIO_LATENT_FPS) * SOUND_PER_LATENT
    tempo = FPS / (fps or FPS)
    wave = media.read_audio(path, samples / SOUND_RATE * tempo, start_seconds) if kind == "video" else None
    if wave is None:
        return torch.zeros(1, 2, samples)
    data, rate = wave
    data = data.float()
    if tempo != 1:
        data = media.at_tempo(data, rate, tempo)
    if data.shape[1] == 1:
        data = data.repeat(1, 2, 1)
    data = data[:, :2]
    if rate != SOUND_RATE:
        import torch.nn.functional as F
        data = F.interpolate(data, size=max(1, round(data.shape[-1] * SOUND_RATE / rate)), mode="linear", align_corners=False)
    if data.shape[-1] < samples:
        data = torch.nn.functional.pad(data, (0, samples - data.shape[-1]))
    return data[..., :samples].clamp(-1, 1)


class Training:
    """H3 loaded for training: the parts as the generation cache keeps them, but the denoiser fully on the card (a backward pass needs all of it)."""

    family = "h3"
    title = NAME
    step = STEP
    batch_limit = BATCH_LIMIT
    fps = FPS
    algorithms = ALGORITHMS

    def __init__(self, ctx, files: dict, weights: str = "stored", say=lambda _t: None):
        self.ctx, self.say = ctx, say
        shas = {part: files[part]["sha256"] for part in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
        key = ("h3-train", tuple(sorted(shas.items())), str(ctx.dtype), weights)
        hit = ctx.cache.get(key)
        if hit is None:
            say(f"loading {NAME} ({weights} weights) to {ctx.device}")
            dtype = torch.float32 if ctx.device.type == "cpu" else ctx.dtype
            model = H3({p: ctx.model_file(s) for p, s in shas.items()}, dtype=dtype, weights=weights, device=ctx.device)
            names = ctx.cache.add(key, model, model.parts())           # no streaming: the whole denoiser goes to the card for the run
            say("model loaded")
        else:
            model, names = hit
        self.model, self.names = model, names

    # --- what a run is made of
    @staticmethod
    def frames(n: int) -> int:
        return frames_for(n)

    @staticmethod
    def fit(available: int) -> int:
        return fit_frames(available)

    # --- the parts of the data
    def encode_text(self, text: str, precision: str = "fp32"):
        """The caption as conditioning, kept on the processor."""
        if precision not in TEXT_PRECISIONS:
            raise ValueError(f"The text encoder runs in {', '.join(TEXT_PRECISIONS)}; {precision!r} is not one of them.")
        with self.ctx.memory.use(self.names["h3.text"], working_bytes=TEXT_WORKING):
            cond = self.model.encode(text, precision)
        return cond._replace(embeds=cond.embeds.cpu(), token_tags=cond.token_tags.cpu())

    def encode_item(self, path, kind: str, size, frames: int, fps: float, start: str, media):
        """(video latent [1,24,t,h,w], sound latent [1,32,2,a]) of one picture or clip, on the processor."""
        width, height = size
        if kind == "video":
            pixels, begins = media.clip_frames(path, frames, fps or FPS, start, width, height)
        else:
            still = media.cover(media.picture(path), width, height)
            pixels, begins = media.to_tensor([still] * frames), 0.0
        x = (pixels.permute(3, 0, 1, 2).unsqueeze(0) * 2 - 1).float()
        with torch.no_grad():
            with self.ctx.memory.use(self.names["h3.vae"]):
                video = self.model.video_vae.encode(x.to(self.ctx.device), self.ctx.device).float().cpu()
            sound = sound_of(path, kind, frames, media, begins, fps)
            with self.ctx.memory.use(self.names["h3.audio"]):
                audio = self.model.audio_vae.encode(sound.to(self.ctx.device)).float().cpu()
        want_v, want_a = shapes_for(width, height, frames)
        if tuple(video.shape) != tuple(want_v) or tuple(audio.shape) != tuple(want_a):
            raise ValueError(f"the latents came out as {list(video.shape)} and {list(audio.shape)}, not the {list(want_v)} and {list(want_a)} a "
                             f"{width}x{height} clip of {frames} frames has")
        return video, audio

    # --- the learning
    @contextlib.contextmanager
    def denoiser(self, working_shapes=None, waiting: int = 0):
        """The denoiser on the card, ready to be trained through. The first `waiting` blocks stay in system memory from the start: a card that
        holds the model only without them never has to hold it whole."""
        blocks = self.blocks(self.model.denoiser)[:max(0, waiting)]
        working = denoise_working(working_shapes) * 3 if working_shapes else None       # a backward pass keeps about three times a sampling step's room
        if blocks:
            from backend.memory import size_of
            working = (working or 0) + max(size_of(b) for b in blocks)                 # one of them visits at a time
        with self.ctx.memory.use(self.names["h3.dit"], working_bytes=working, stay=blocks) as module:
            module.requires_grad_(False)
            yield module

    def targets(self, module):
        return lora_targets(module)

    def blocks(self, module):
        return list(module.blocks)

    @staticmethod
    def _safe(hook):
        """A block hook whose block runs out of place wherever it runs: a checkpoint runs it again during the backward pass, outside the forward's own `differentiable()`."""
        def wrapped(i, x, inner):
            def again(y):
                with dit.differentiable():
                    return inner(y)
            return hook(i, x, again)
        return wrapped

    def loss(self, module, item: dict, level: float, seed: int, criterion, hooks=None):
        """The loss of one noised item. `item`: {"video", "audio", "cond"}; `hooks`: block hooks (checkpointing)."""
        ms, device = self.model.sampling, self.ctx.device
        scale = ms.audio_scale
        gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        video, audio = item["video"].float(), S.scale_audio(item["audio"].float(), scale)
        shapes = [video.shape, audio.shape]
        noise, _ = S.pack_latents([torch.randn(video.shape, generator=gen), torch.randn(audio.shape, generator=gen)])
        clean, _ = S.pack_latents([video, audio])
        sigma = torch.tensor([level], dtype=torch.float32)
        x = ms.noise_scaling(sigma, noise, clean).to(device)
        cond = item["cond"]
        with torch.no_grad():
            text = module.preprocess_text_embeds(cond.embeds.to(device=device, dtype=module.dtype or torch.float32))
        payload = dit.make_payload(text_token_tags=cond.token_tags.to(device), seed=int(seed), audio_scale=scale)
        extra = {"block": [self._safe(h) for h in hooks]} if hooks else {}
        with dit.differentiable():
            xv, xa = S.unpack_latents(x, shapes)
            out, _ = S.pack_latents(module(xv, xa, float(level), text, payload, sigma_shift_video=ms.shift, sigma_shift_audio=ms.audio_shift, **extra))
        denoised = ms.calculate_denoised(sigma.to(device), out, x)
        # the denoiser answers with the clean latents; weighing its error by 1 / level squared makes it the velocity loss
        return criterion(denoised.float(), clean.to(device).float()) / (level ** 2)
