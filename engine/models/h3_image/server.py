"""MiniMax H3-Image: prompt (and up to 16 pictures) -> one image, sampled, decoded, saved as PNG.

The text encoder, the VAE files and the denoiser blocks are H3's own; the denoiser here has no sound stream and takes its noise
levels from the grid its checkpoint was distilled on. Sizes and wording follow ComfyUI's MiniMaxH3ImageConditioning.
"""

import contextlib
import math
import re
from pathlib import Path
from typing import Dict

import torch

from backend import weights
from backend import gguf_weights
from backend.quant import install_quantized
from engine.models.h3 import dit
from engine.models.h3 import sampling as S
from engine.models.h3.server import (TEXT_PRECISIONS, TEXT_WORKING, WORKING_BASE, _cast_and_load, _say, changing_weights, finish_lazy, int8_denoiser, load_text_encoder,
                                     load_video_vae, mxfp8_denoiser, fp8_denoiser, packed_note, room_unpacked)

CANVAS_MULTIPLE = 32
IMAGE_SIZE = 2048
IMAGE_REF_SHORT_EDGE = 1024                    # Qwen sees each picture at a 1024 short edge
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048            # the VAE at a short edge within 1024 to 2048
MAX_REFERENCES = 16
from engine.models.h3_image import WEIGHTS as _DECLARED_WEIGHTS
WEIGHTS = ("stored",) + tuple(_DECLARED_WEIGHTS)
SAMPLING_KEYS = {"steps": int, "sampler": str, "schedule": str}
WORKING_PER_TOKEN = 192 << 10


def load_image_denoiser(path, dtype=torch.float32):
    tensors, meta = weights.header(path)
    sd = weights.mapped(path, dit.key_prefix_of(tensors), packed=True)
    cfg = dit.config_from_state_dict(gguf_weights.logical_view(sd), meta)
    if cfg is None or cfg.pop("image_model") != "minimax_h3_image":
        raise ValueError(f"{Path(path).name} is not a MiniMax H3-Image denoiser.")
    if "pdd_sigmas" not in cfg:
        raise ValueError(f"{Path(path).name} does not say which noise levels it was distilled on (pdd_sigmas).")
    with torch.device("meta"):
        model = dit.MiniMaxH3ImageModel(**cfg, dtype=dtype)
    return _cast_and_load(model, install_quantized(model, sd, device="meta"), keep_stored=(torch.bfloat16, torch.float16))


def size_short_edge(width, height, low, high):
    """Aspect-preserving scale putting the short edge inside [low, high], rounded to the canvas grid."""
    scale = min(max(min(width, height), low), high) / min(width, height)
    scale = min(scale, max(1.0, 4.0 * high / max(width, height)))      # a very long, thin picture never grows past a few times the long edge limit
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


class H3Image:
    def __init__(self, files: Dict[str, Path], dtype=torch.float32, weights: str = "stored", device=None, check=lambda: None):
        """`check` runs between the parts and raises when the run was stopped."""
        from engine.models.h3.tokenizer import H3Tokenizer
        self.text_encoder = load_text_encoder(files["text_encoder"])
        check()
        self.tokenizer = H3Tokenizer()
        self.denoiser = load_image_denoiser(files["denoiser"], dtype)
        check()
        self.weights_note = (mxfp8_denoiser(self.denoiser, device) if weights == "mxfp8"
                             else int8_denoiser(self.denoiser, device) if weights == "int8"
                             else fp8_denoiser(self.denoiser) if weights == "fp8" else "")
        check()
        self.vae, self.vae_info = load_video_vae(files["video_vae"], torch.float32 if dtype == torch.float32 else torch.float16)
        if self.vae_info.kind not in ("h3_image", "ph3_image"):
            raise ValueError(f"{Path(files['video_vae']).name} is not an H3-Image VAE (it decodes video).")
        self.sampling = S.ModelSamplingImage(self.denoiser.pdd_sigmas)

    family = "h3_image"

    def parts(self):
        return {"h3i.text": self.text_encoder, "h3i.dit": self.denoiser, "h3i.vae": self.vae}

    def components(self):
        return {"denoiser": self.denoiser, "text_encoder": self.text_encoder}

    def encode(self, prompt, precision="fp32", images=()):
        self.text_encoder.compute_dtype = TEXT_PRECISIONS[precision]
        with torch.no_grad():
            return self.text_encoder.encode(self.tokenizer, prompt, images=list(images), picture_label="Picture %d: ")

    def encode_picture(self, image, device):
        """[1, H, W, 3] in 0..1 -> the picture's latent [1, 24, 1, H/16, W/16]."""
        from engine.models.h3.vae import encode_images
        with torch.no_grad():
            return encode_images(self.vae, self.vae_info, image, device).cpu()

    def decode(self, latent):
        from engine.models.h3.vae import decode_latents
        with torch.no_grad():
            pictures = decode_latents(self.vae, self.vae_info, latent.to(next(self.vae.parameters()).device)).cpu()
        return pictures[:, 0] if pictures.ndim == 5 else pictures          # one picture has no time axis: [1, H, W, 3]

    def denoise(self, cond, shape, seed, sigmas, stepper, hooks, device, wrap=None, state=None, run_hooks=None, refs=None,
                stepper_wrap=None, noise_edit=None):
        """Flow sampling of one image latent [1, 24, 1, h, w]; returns the clean latent."""
        ms = self.sampling
        noise = torch.randn(shape, generator=torch.manual_seed(seed))
        if noise_edit is not None:
            noise = noise_edit([noise])[0]
        text = self.denoiser.preprocess_text_embeds(cond.embeds.to(device=device, dtype=self.denoiser.dtype or torch.float32))
        held = [{k: (v.to(device, dtype=torch.float32) if torch.is_tensor(v) else v) for k, v in r.items()} for r in (refs or [])]
        payload = dit.make_payload(refs=held or None, text_token_tags=cond.token_tags.to(device), seed=seed)
        extra = {}
        provider = getattr(state, "attention", "sdpa")
        if run_hooks is not None and (run_hooks.has("attention") or provider != "sdpa"):
            from backend import attention as attention_providers
            extra["attend"] = run_hooks.wrap("attention", attention_providers.function(provider))
        if run_hooks is not None and run_hooks.has("block"):
            extra["block"] = [lambda i, x, inner: run_hooks.wrap_block(i, inner)(x)]
        if state is not None:
            state.payload = payload
        sig = sigmas.to(device)

        def denoise(x, sigma):
            words = text
            if run_hooks is not None and run_hooks.text_edits:
                edited = cond.embeds.to(device=device, dtype=self.denoiser.dtype or torch.float32)
                for edit in run_hooks.text_edits:
                    edited = edit(edited)
                words = self.denoiser.preprocess_text_embeds(edited)
            out = self.denoiser(x, float(sigma.reshape(-1)[0]), words, payload, sample_sigmas=sig, **extra)
            return ms.calculate_denoised(sigma.reshape(-1)[:1], out, x)

        step_fn = (stepper_wrap or (lambda fn: fn))(stepper)
        if wrap is not None:
            denoise, step_fn = wrap("model_call", denoise), wrap("loop", step_fn)
        x = ms.noise_scaling(sigmas[:1], noise, torch.zeros_like(noise)).to(device)
        with torch.no_grad():
            x = step_fn(denoise, x, sig, {**(hooks or {}), "sampling": ms, "seed": seed})
        return x.cpu()


def sampling_settings(manifest) -> dict:
    from . import BASELINE
    from backend.sampling import schedules, steppers
    values = {k: BASELINE["defaults"][k] for k in SAMPLING_KEYS}
    given = dict(manifest.get("sampling") or {})
    unknown = sorted(set(given) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"MiniMax H3-Image has no sampling setting {unknown[0]!r}.")
    values.update(given)
    for key, kind in SAMPLING_KEYS.items():
        if isinstance(values[key], bool) or not isinstance(values[key], kind):
            raise ValueError(f"The sampling setting {key} has the wrong type.")
    if not 1 <= values["steps"] <= 200:
        raise ValueError("Steps must be between 1 and 200.")
    if values["sampler"] not in steppers.STEPPERS:
        raise ValueError(f"MiniMax H3-Image has no sampler {values['sampler']!r}.")
    if values["schedule"] not in schedules.SCHEDULES:
        raise ValueError(f"MiniMax H3-Image has no schedule {values['schedule']!r}.")
    return values


def pictures_of(manifest, ctx):
    """The pictures the job carries in the order the prompt names them: the start picture (Picture 1, the one to edit), then reference_1 ... ."""
    from backend import pictures
    media = (manifest.get("inputs") or {}).get("media") or {}
    found = [item for item in (media.get("source_image") or [])[:1]]
    numbered = sorted(((int(r.rsplit("_", 1)[-1]), r) for r in media if r.startswith("reference_") and r.rsplit("_", 1)[-1].isdigit()))
    for _, role in numbered:
        found += (media[role] or [])[:1]
    if len(found) > MAX_REFERENCES:
        raise ValueError(f"MiniMax H3-Image reads at most {MAX_REFERENCES} pictures; the job carries {len(found)}.")
    return [pictures.load(ctx.assets.path(item["sha256"])) for item in found]


PH3_VISION_PIXELS = 1_000_000
PH3_EDIT = "Edit <Picture 1>. {}"
# an edit brief from the prompt upsampler, or an instruction that already names the picture to edit, is encoded as it is
PH3_EDIT_VERBATIM = re.compile(r"\s*(Edit <Picture \d+>|subject_definitions:)")


def size_within_area(width, height, pixels):
    """Aspect-preserving scale (down only) to `pixels`, rounded to the canvas grid."""
    scale = min(1.0, math.sqrt(pixels / (width * height)))
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


def resize(image, width, height):
    from engine.models.h3.references import resize as lanczos
    return image[..., :3] if (image.shape[2], image.shape[1]) == (width, height) else lanczos(image, width, height)


def run(manifest, ctx) -> dict:
    from backend.sampling import schedules, steppers
    size = manifest["size"]
    width, height = size["width"], size["height"]
    if width % 16 or height % 16 or width < 16 or height < 16:
        raise ValueError(f"A picture's size is a multiple of 16; {width}x{height} is not.")
    settings = sampling_settings(manifest)
    precision = manifest["model"].get("text_precision", "fp32")
    if precision not in TEXT_PRECISIONS:
        raise ValueError(f"The text encoder runs in {', '.join(TEXT_PRECISIONS)}; {precision!r} is not one of them.")
    weights_kind = manifest["model"].get("weights", "stored")
    if weights_kind not in WEIGHTS:             # a format this model has no fast path for: it runs as stored, said and never refused
        ctx.note("MiniMax H3-Image", f"{weights_kind} weights have no fast path for this model; it runs on the plain path")
        weights_kind = "stored"
    if weights_kind == "mxfp8":
        from backend.quant import mxfp8_fast
        if not mxfp8_fast(ctx.device):             # still runs, on the plain (slower) path: said, never refused
            ctx.note("MiniMax H3-Image", f"mxfp8 weights have fast kernels only on NVIDIA Blackwell cards; on {ctx.device} they run on the plain path, which is slower")
    files = manifest["model"]["files"]
    shas = {part: files[part]["sha256"] for part in ("denoiser", "text_encoder", "video_vae")}
    key = ("h3_image", tuple(sorted(shas.items())), str(ctx.dtype), weights_kind)
    hit = ctx.cache.get(key)
    if hit is None:
        _say(ctx, f"loading MiniMax H3-Image ({weights_kind} weights) to {ctx.device}", compact="Loading MiniMax H3-Image")
        dtype = torch.float32 if ctx.device.type == "cpu" else ctx.dtype
        model = H3Image({p: ctx.model_file(s) for p, s in shas.items()}, dtype=dtype, weights=weights_kind, device=ctx.device, check=ctx.check_cancel)
        if model.weights_note:
            ctx.note("MiniMax H3-Image", model.weights_note)
        names = ctx.cache.add(key, model, model.parts(), stream={"h3i.dit": "blocks", "h3i.text": "model.layers"})
    else:
        model, names = hit
    hooks = ctx.hooks
    ctx.join("load", model=model)

    ctx.check_cancel()
    originals = pictures_of(manifest, ctx)
    prepared = {"prompt": manifest["inputs"]["prompt"], "width": width, "height": height, "media": (manifest.get("inputs") or {}).get("media") or {}}
    ctx.join("prepare", model=model, values=prepared)
    ph3 = model.vae_info.kind == "ph3_image"
    if ph3 and originals:                     # p-h3-image: a short instruction becomes an edit of Picture 1; pictures keep to a pixel area
        text = prepared["prompt"]
        prepared["prompt"] = text.strip() if PH3_EDIT_VERBATIM.match(text) else PH3_EDIT.format(text)
        vision = [resize(p, *size_within_area(p.shape[2], p.shape[1], PH3_VISION_PIXELS)) for p in originals]
    else:
        vision = [resize(p, *size_short_edge(p.shape[2], p.shape[1], IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE)) for p in originals]
    _say(ctx, "encoding the prompt" + (f" with {len(vision)} picture(s)" if vision else ""), compact="Encoding prompt")
    with ctx.memory.use(names["h3i.text"], working_bytes=TEXT_WORKING):
        cond = model.encode(prepared["prompt"], precision, images=vision)
    ctx.check_cancel()
    refs = []
    if originals:
        with ctx.memory.use(names["h3i.vae"]):
            for p in originals:
                fitted = size_within_area(p.shape[2], p.shape[1], width * height) if ph3 else size_short_edge(p.shape[2], p.shape[1], IMAGE_REF_SHORT_EDGE, IMAGE_REF_VAE_MAX_SHORT_EDGE)
                z = model.encode_picture(resize(p, *fitted), ctx.device)
                refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})
    shape = torch.Size([1, 24, 1, height // 16, width // 16])
    base = schedules.SCHEDULES[settings["schedule"]](model.sampling, settings["steps"])
    hooks.state.steps = len(base) - 1
    values = {"stepper_wrap": None, "noise_edit": None, "prompt": cond.embeds, "text_tags": cond.token_tags}
    ctx.join("sample", model=model, values=values)
    sigmas = hooks.schedule(base)
    hooks.state.steps = len(sigmas) - 1
    steps = hooks.state.steps

    def before(i, sigma, x):
        ctx.check_cancel()

    def after(i, x, denoised):
        if not torch.isfinite(denoised).all():
            raise FloatingPointError(f"The denoiser returned NaN or infinity at step {i + 1}.")
        ctx.progress(i + 1, steps)

    if hooks.merges:
        ctx.note("LoRA", "Merge into the weights is not used with this model: the LoRAs work beside the weights, with the same strength")
    hooks.merge_in(ctx.device, False)             # this model does not fold LoRA into its weights: what a module asked to merge rides beside the layer instead
    _say(ctx, f"sampling {steps} steps at {width}x{height}")
    tokens = (height // 32) * (width // 32) + sum((r["latent_h"] // 2) * (r["latent_w"] // 2) for r in refs)          # the pictures ride in the same sequence
    working = WORKING_BASE + tokens * WORKING_PER_TOKEN
    if names["h3i.dit"] in getattr(ctx.memory, "parts", {}):                    # a packed (3 to 6 bit) file: unpacked once where the card has the room
        ctx.memory.release(names["h3i.dit"])
        with changing_weights(ctx, key):
            finish_lazy(model.denoiser, ctx.device, ctx.memory.parts[names["h3i.dit"]], room_unpacked(ctx.memory, names["h3i.dit"], model.denoiser, working))
        if packed_note(model.denoiser):
            ctx.note("MiniMax H3-Image", packed_note(model.denoiser))
    with ctx.memory.use(names["h3i.dit"], working_bytes=working):
        latent = model.denoise(cond, shape, manifest["seed"], sigmas, steppers.STEPPERS[settings["sampler"]], hooks.stepper(before, after),
                               ctx.device, wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, refs=refs,
                               stepper_wrap=values["stepper_wrap"], noise_edit=values["noise_edit"])
    ctx.check_cancel()
    ctx.memory.release(names["h3i.dit"])
    ctx.join("decode", model=model)
    _say(ctx, "decoding the picture", compact="Decoding image")
    with ctx.memory.use(names["h3i.vae"]):
        pixels = model.decode(latent)
    if not torch.isfinite(pixels).all():
        raise FloatingPointError("The image decoder returned NaN or infinity.")
    station = {"pictures": pixels}
    ctx.join("post", model=model, values=station)
    ctx.join("save", model=model)
    from engine.models.sd15.server import _png
    return {"picture": [ctx.save(_png(station["pictures"][0], ctx.job_id), "image/png")]}
