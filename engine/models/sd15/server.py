"""Server side of the SD 1.5 model: read a checkpoint, encode prompts, denoise, decode."""

from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from backend import attention, weights
from backend.sampling.discrete import DiscreteEps

from . import clip as clip_mod
from . import tokenizer as tok_mod
from .unet import CrossAttention, UNet, sdpa
from .vae import SCALE, AutoencoderKL

UNET, CLIP, VAE = "model.diffusion_model.", "cond_stage_model.transformer.", "first_stage_model."

SIGNATURE = {
    UNET: {"input_blocks.0.0.weight": (320, 4, 3, 3), "input_blocks.1.1.proj_in.weight": (320, 320, 1, 1),
           "out.2.weight": (4, 320, 3, 3)},
    CLIP: {"text_model.embeddings.token_embedding.weight": (49408, 768),
           "text_model.final_layer_norm.weight": (768,)},
    VAE: {"decoder.conv_in.weight": (512, 4, 3, 3), "encoder.conv_out.weight": (8, 512, 3, 3)},
}
WHAT = {UNET: "SD 1.5 denoiser", CLIP: "SD 1.5 text encoder", VAE: "SD 1.5 image decoder"}


def check(path) -> None:
    """Refuse a file that is not a full SD 1.5 checkpoint, before reading weights."""
    tensors, _ = weights.header(path)
    for prefix, expected in SIGNATURE.items():
        weights.require(path, tensors, prefix, expected, WHAT[prefix])


class SD15:
    family = "sd15"

    def __init__(self, path, dtype: torch.dtype = torch.float32, attend=None, stop=lambda: None):
        """`stop` runs between the parts and raises when the run was stopped."""
        check(path)
        self.path, self.dtype = Path(path), dtype
        self.sampling = DiscreteEps()
        self.tokenizer = tok_mod.Tokenizer()
        self.unet = UNet(**({"attend": attend} if attend else {})).to(dtype).eval()
        self.clip = clip_mod.ClipL().float().eval()          # text encoding stays in float32
        self.vae = AutoencoderKL().to(dtype).eval()
        stop()
        weights.assign(self.unet, weights.load(path, UNET), WHAT[UNET])
        stop()
        state = weights.load(path, CLIP)
        state.pop("text_model.embeddings.position_ids", None)
        state.pop("text_projection.weight", None)
        state.pop("logit_scale", None)
        weights.assign(self.clip, state, WHAT[CLIP])
        vae_state = {k: v for k, v in weights.load(path, VAE).items() if not k.startswith("loss.")}
        weights.assign(self.vae, vae_state, WHAT[VAE])
        for m in (self.unet, self.clip, self.vae):
            m.requires_grad_(False)

    def parts(self) -> Dict[str, torch.nn.Module]:
        return {"sd15.unet": self.unet, "sd15.clip": self.clip, "sd15.vae": self.vae}

    def components(self) -> Dict[str, torch.nn.Module]:
        """The parts a feature module may aim at, by their role, named as the checkpoint names their weights."""
        return {"denoiser": self.unet, "text_encoder": self.clip}

    @torch.no_grad()
    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """(context (1, 77*k, 768), pooled (1, 768)). Long prompts are cut into 77-token windows and joined."""
        device = next(self.clip.parameters()).device
        outs, pooled = [], None
        for window in self.tokenizer.chunks(text):
            hidden, pool = self.clip(torch.tensor([window], device=device))
            outs.append(hidden)
            pooled = pool if pooled is None else pooled
        return torch.cat(outs, dim=1), pooled

    def model_call(self, x: torch.Tensor, sigma: torch.Tensor, context: torch.Tensor,
                   block: Optional[List] = None) -> torch.Tensor:
        """The denoised x0 for x at noise level sigma."""
        ms = self.sampling
        xc = ms.model_input(sigma, x).to(self.dtype)
        t = ms.timestep(sigma).float()
        eps = self.unet(xc, t, context.to(self.dtype), block=block).float()
        return ms.denoised(sigma, eps, x)

    @staticmethod
    def latent_in(latent: torch.Tensor) -> torch.Tensor:
        return latent * SCALE

    @staticmethod
    def latent_out(latent: torch.Tensor) -> torch.Tensor:
        return latent / SCALE

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        device = next(self.vae.parameters()).device
        return self.vae.decode(latent.to(device, self.dtype)).float()

    @torch.no_grad()
    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        device = next(self.vae.parameters()).device
        return self.vae.encode(pixels.to(device, self.dtype)).float()


# --- the baseline run ---------------------------------------------------------------------------

SAMPLING_KEYS = {"steps": int, "cfg": (int, float), "sampler": str, "schedule": str}
MAX_SIDE = 2048


def sampling_settings(manifest) -> dict:
    """The run's sampling values: the manifest's, over the declaration's defaults, checked."""
    from . import BASELINE
    from backend.sampling import schedules, steppers
    values = {k: BASELINE["defaults"][k] for k in SAMPLING_KEYS}
    given = dict(manifest.get("sampling") or {})
    unknown = sorted(set(given) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"SD 1.5 has no sampling setting {unknown[0]!r}.")
    values.update(given)
    for key, kind in SAMPLING_KEYS.items():
        if isinstance(values[key], bool) or not isinstance(values[key], kind):
            raise ValueError(f"The sampling setting {key} has the wrong type.")
    if not 1 <= values["steps"] <= 200:
        raise ValueError("Steps must be between 1 and 200.")
    if not 0.0 <= float(values["cfg"]) <= 30.0:
        raise ValueError("CFG must be between 0 and 30.")
    if values["sampler"] not in steppers.STEPPERS:
        raise ValueError(f"SD 1.5 has no sampler {values['sampler']!r}.")
    if values["schedule"] not in schedules.SCHEDULES:
        raise ValueError(f"SD 1.5 has no schedule {values['schedule']!r}.")
    return values


def run(manifest, ctx) -> dict:
    """The floor: prompt plus an empty latent, sampled, decoded, saved. Returns {"picture": [sha256]}.

    `ctx` is the server's job context: `memory`, `model_file(sha256)`, `device`, `dtype`,
    `job_id`, `progress(done, total)`, `check_cancel()`, `save(bytes, kind)` and `cache` (loaded models).
    """
    from backend.sampling import guidance, schedules, steppers

    size = manifest["size"]
    width, height = size["width"], size["height"]
    if width % 8 or height % 8 or not (64 <= width <= MAX_SIDE and 64 <= height <= MAX_SIDE):
        raise ValueError(f"SD 1.5 sizes are multiples of 8 from 64 to {MAX_SIDE}; {width}x{height} is not.")
    settings = sampling_settings(manifest)
    sha = manifest["model"]["files"]["denoiser"]["sha256"]
    key = ("sd15", sha, str(ctx.dtype))
    hit = ctx.cache.get(key)
    if hit is None:
        model = SD15(ctx.model_file(sha), dtype=ctx.dtype, stop=ctx.check_cancel)
        names = ctx.cache.add(key, model, model.parts())
    else:
        model, names = hit
    hooks = ctx.hooks
    provider = getattr(hooks.state, "attention", attention.SDPA)
    attend = sdpa if provider == attention.SDPA else partial(sdpa, kernel=attention.function(provider))
    for layer in model.unet.modules():
        if isinstance(layer, CrossAttention):
            layer.attend = attend
    ctx.join("load", model=model)

    ctx.check_cancel()
    prepared = {"prompt": manifest["inputs"]["prompt"], "width": width, "height": height}                 # the prompt enhancer may rewrite it here
    ctx.join("prepare", model=model, values=prepared)
    with ctx.memory.use(names["sd15.clip"]):
        cond, _ = model.encode(prepared["prompt"])
        uncond, _ = model.encode(manifest["inputs"].get("negative") or "")
    ctx.check_cancel()

    steps = settings["steps"]
    gen = torch.Generator(device="cpu").manual_seed(manifest["seed"])
    noise = torch.randn((1, 4, height // 8, width // 8), generator=gen, dtype=torch.float32)
    sigmas = hooks.schedule(schedules.SCHEDULES[settings["schedule"]](model.sampling, steps))
    hooks.state.steps = len(sigmas) - 1
    ctx.join("sample", model=model)
    with ctx.memory.use(names["sd15.unet"]):
        device = ctx.device
        x = model.sampling.start_noise(sigmas[0], noise, model.latent_in(torch.zeros_like(noise))).to(device)
        sig = sigmas.to(device)
        together = device.type != "cpu"
        denoise = guidance.cfg(hooks.wrap("model_call", model.model_call), cond, uncond, float(settings["cfg"]),
                               hooks=hooks.guidance(), together=together)

        def before(i, sigma, x):
            ctx.check_cancel()

        def after(i, x, denoised):
            if not torch.isfinite(denoised).all():
                raise FloatingPointError(f"The denoiser returned NaN or infinity at step {i + 1}.")
            ctx.progress(i + 1, steps)

        with torch.no_grad():
            loop = hooks.wrap("loop", steppers.STEPPERS[settings["sampler"]])
            samples = loop(denoise, x, sig, hooks.stepper(before, after, sampling=model.sampling, seed=manifest["seed"]))
        samples = model.latent_out(samples).cpu()
    ctx.check_cancel()
    ctx.join("decode", model=model)
    with ctx.memory.use(names["sd15.vae"]):
        pixels = model.decode(samples)
    if not torch.isfinite(pixels).all():
        raise FloatingPointError("The image decoder returned NaN or infinity.")
    ctx.join("post", model=model)
    ctx.join("save", model=model)
    return {"picture": [ctx.save(_png(pixels[0], ctx.job_id), "image/png")]}


def _png(pixels: torch.Tensor, job: str) -> bytes:
    import io
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    array = (pixels.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    info = PngInfo()
    info.add_text("funui_job", job)
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG", pnginfo=info)
    return out.getvalue()
