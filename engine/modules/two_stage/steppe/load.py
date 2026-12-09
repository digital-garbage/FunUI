"""Reading a Steppe H3 video model file: its metadata names the kind and the network's size."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .network import H3VideoConfig, H3VideoUpscalerTransformer
from .sampling import UpscaleSettings, upscale_latents

FORMAT_KEY = "steppe.format"
KIND_FLOW = "flow"                       # the base model: 1 to 200 steps, shift 2, 30 by default
KIND_DISTILLED = "multistep_student"     # the four-step model: uniform Euler steps, 1 to 4
BASE_STEPS = (30, 2.0)
DISTILLED_STEPS = (4, 1.0)


# The released files carry the research code's metadata (architecture, vae, model_config) rather than steppe.* keys; both are read.
RESEARCH_ARCHITECTURES = {"H3VideoUpscalerTransformer": KIND_FLOW, "H3VideoMultistepStudentTransformer": KIND_DISTILLED}


def read_info(path) -> dict | None:
    """-> {name, kind, latent_space, config} from the file's metadata, or None when it is no Steppe file."""
    with safe_open(str(path), framework="pt") as f:
        meta = dict(f.metadata() or {})
    if FORMAT_KEY not in meta:
        if "model_config" in meta and meta.get("architecture") in RESEARCH_ARCHITECTURES or "model_config" in meta and meta.get("vae"):
            kind = RESEARCH_ARCHITECTURES.get(meta.get("architecture", ""), "")
            return {"name": Path(str(path)).stem, "kind": kind, "latent_space": meta.get("vae", ""), "config": json.loads(meta["model_config"])}
        return None
    return {"name": meta.get("steppe.name", ""), "kind": meta.get("steppe.kind", ""), "latent_space": meta.get("steppe.latent_space", ""),
            "config": json.loads(meta.get("steppe.model_config", "{}"))}


def is_h3_video_upscaler(path) -> str:
    """"" when the file is a Steppe model for the H3 video VAE; else a sentence saying what it is."""
    info = read_info(path)
    if info is None:
        return "it is not a Steppe model file (it has no Steppe metadata)"
    if info["latent_space"] != "h3_video":
        return f"it is a Steppe model for another VAE ({info['latent_space'] or 'unknown'}), not the MiniMax H3 video VAE"
    if info["kind"] not in (KIND_FLOW, KIND_DISTILLED):
        return f"its kind '{info['kind']}' is not one FunUI can run"
    return ""


class SteppeUpscaler:
    """A loaded model: 2x height and width and/or 2x frame rate of H3 video latents."""

    def __init__(self, model: H3VideoUpscalerTransformer, info: dict):
        self.model, self.info = model, info

    @property
    def distilled(self) -> bool:
        return self.info["kind"] == KIND_DISTILLED

    def resolve(self, settings: UpscaleSettings) -> UpscaleSettings:
        steps, shift = DISTILLED_STEPS if self.distilled else BASE_STEPS
        if self.distilled:
            if settings.steps is not None and settings.steps not in (1, 2, 3, 4):
                raise ValueError("The four-step Steppe model takes 1 to 4 steps.")
            if settings.shift not in (None, 1.0):
                raise ValueError("The four-step Steppe model uses uniform steps (shift 1).")
        return replace(settings, noise_scale=1.0 if settings.noise_scale is None else settings.noise_scale,
                       steps=steps if settings.steps is None else settings.steps, shift=shift if settings.shift is None else settings.shift)

    def upscale(self, latents: torch.Tensor, settings: UpscaleSettings, device=None, on_pass=lambda: None) -> torch.Tensor:
        """[B, 24, T, H, W] -> [B, 24, T_hr, H_hr, W_hr] float32 on the CPU; the model is not moved."""
        device = torch.device(device) if device is not None else self.model.input_conv.weight.device
        return upscale_latents(self.model, latents, self.resolve(settings), device, on_pass)


def build(info: dict) -> H3VideoUpscalerTransformer:
    return H3VideoUpscalerTransformer(H3VideoConfig(**info["config"]), guided=info["kind"] == KIND_DISTILLED)


def load(path, dtype=torch.bfloat16) -> SteppeUpscaler:
    """The file's model on the CPU in `dtype`, ready to run. Raises ValueError with a sentence when the file does not fit."""
    why = is_h3_video_upscaler(path)
    if why:
        raise ValueError(f"{getattr(path, 'name', path)}: {why}.")
    info = read_info(path)
    model = build(info).to(dtype)
    model.residual_mean = model.residual_mean.float()
    model.residual_std = model.residual_std.float()
    model.load_state_dict(load_file(str(path)))
    model.eval().requires_grad_(False)
    return SteppeUpscaler(model, info)
