"""AnyFlow 2.0 on the run: the file's LoRA pairs ride beside their layers, its curvature heads blend per step, Euler walks its nodes."""

import copy
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from . import head

_kept = {}           # the parsed file, so a new seed or prompt does not read it again (CPU tensors)
SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0
_HEADS = {"proj_out.basis_proj": ("final_layer.video_out", SHIFT_VIDEO), "audio_proj_out.basis_proj": ("final_layer.audio_out", SHIFT_AUDIO)}


class File:
    """What an AnyFlow file holds: the steps and last-step scale it was trained for, the LoRA tensors, and the head pairs by layer."""

    def __init__(self, label, steps, scale, trunk, heads):
        self.label, self.steps, self.scale, self.trunk, self.heads = label, steps, scale, trunk, heads


def parse(path, label=""):
    from safetensors import safe_open
    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for name in f.keys():
            tensors[name] = f.get_tensor(name)
    if "horizon_steps" not in meta or "horizon_final_step_scale" not in meta:
        raise ValueError(f"{label or path} is not an AnyFlow 2.0 adapter (its header names no horizon_steps and horizon_final_step_scale)")
    if meta.get("horizon_basis", "triangular") != "triangular":
        raise ValueError(f"{label or path} uses a '{meta['horizon_basis']}' basis; only the triangular one is known here")
    steps, scale = int(meta["horizon_steps"]), float(meta["horizon_final_step_scale"])
    if steps < 1 or not (scale > 0) or scale == float("inf"):
        raise ValueError(f"{label or path} has steps {steps} and a last-step scale of {scale}, which cannot be run")
    heads = {}
    for root in _HEADS:
        pair = {side: tensors.pop(f"{root}.lora_{side}.weight", None) for side in ("A", "B")}
        if pair["A"] is None or pair["B"] is None:
            raise ValueError(f"{label or path} has no curvature head for {root.split('.')[0]}")
        heads[root] = (pair["A"], pair["B"])
    return File(label or str(path), steps, scale, tensors, heads)


def parsed(path, label):
    stamp = (str(path), os.path.getmtime(path), os.path.getsize(path))
    if _kept.get("stamp") != stamp:
        _kept.clear()
        _kept.update(stamp=stamp, file=parse(path, label))
    return _kept["file"]


def nodes(steps, scale):
    """The raw noise times of a run (steps + 1 values, 1 down to 0): even apart, the last step the given share of the others."""
    return [1.0 - i / (steps - 1 + scale) for i in range(steps)] + [0.0]


def sigmas(raw, shift):
    t = torch.tensor(raw, dtype=torch.float64)
    return (shift * t / (1.0 + (shift - 1.0) * t)).float()


class Curvature:
    """One output layer's 128 copies: the file's LoRA pair on a layer that is the same in every copy, blended for the current step."""

    def __init__(self, layer, pair, strength):
        down, up = pair
        out = int(layer.out_features)
        if up.shape[0] % out or up.shape[1] != down.shape[0] or down.shape[1] != int(layer.in_features):
            raise ValueError(f"the file's curvature head does not fit this model's output layer ({tuple(up.shape)} and {tuple(down.shape)} "
                             f"for {int(layer.in_features)} to {out})")
        self.bases = up.shape[0] // out
        self.down = down.float()
        self.up = up.float().reshape(self.bases, out, -1)
        self.strength = strength
        self.mix = torch.ones(self.bases) / self.bases
        self.cache = {}

    def put(self, raw_from, raw_to, shift):
        self.mix = head.coefficients(raw_from, raw_to, shift, self.bases)

    def hook(self, module, args, output):
        x = args[0]
        key = x.device
        if key not in self.cache:
            self.cache[key] = (self.down.to(key), self.up.to(key))
        down, up = self.cache[key]
        mix = self.mix.to(key)
        # sum_k mix_k * (W + B_k A) x = (sum mix) * W x + (sum mix_k B_k) (A x): the copies share W, so one layer answers for all of them
        blended = torch.einsum("k,kor->or", mix, up) * self.strength
        return (mix.sum() * output.float() + F.linear(F.linear(x.float(), down), blended)).to(output.dtype)


def sample(run) -> None:
    from engine.modules.lora.keys import match
    from engine.modules.lora.server import _addition
    s = run.settings
    sha = s.get("adapter") or ""
    if not sha:
        raise ValueError("AnyFlow: no adapter file is picked. Pick the AnyFlow 2 file made for your model.")
    path = Path(run.ctx.model_file(sha))
    file = parsed(path, path.name)
    strength = max(0.0, min(2.0, float(s.get("strength", 1.0))))
    denoiser = run.model.denoiser
    found = match(file.trunk, run.model.components(), getattr(run.model, "family", ""))
    if not found.found or found.dropped or found.unplaced or found.other:
        raise ValueError(f"{file.label} does not fit this model: {len(found.found)} layers matched, {found.dropped} have another shape, "
                         f"{found.unplaced} have no place here (is it the file for this model: Ref2VA or T2VA?)")
    layers = dict(denoiser.named_modules())
    for component, name, pair in found.found:
        if component != "denoiser":
            raise ValueError(f"{file.label} has weights for the text encoder, which an AnyFlow file does not have: is it another kind of LoRA?")
        scale = strength * (pair.alpha / pair.down.shape[0] if pair.alpha is not None else 1.0)
        run.hooks.additions.add(layers[name], _addition(layers[name], pair, scale))
    curves = {}
    for root, (layer_name, shift) in _HEADS.items():
        layer = layers.get(layer_name)
        if layer is None:
            raise ValueError("this model has no sound output layer to put the AnyFlow head on")
        if getattr(denoiser.final_layer, "pdd_steps", 1) != 1:
            raise ValueError("this model's output layers already carry several heads (a PDD file); AnyFlow cannot be put on them")
        curves[root] = (Curvature(layer, file.heads[root], strength), shift)
        run.hooks.additions.handles.append(layer.register_forward_hook(curves[root][0].hook))

    own = copy.copy(run.model.sampling)
    own.shift, own.audio_shift = SHIFT_VIDEO, SHIFT_AUDIO
    run.values["sampling"] = own
    raw = nodes(file.steps, file.scale)
    grid = sigmas(raw, SHIFT_VIDEO)
    run.hooks.add("schedule", lambda sig: grid.to(device=sig.device, dtype=sig.dtype))
    from backend.sampling import steppers
    run.values["stepper_wrap"] = lambda fn: steppers.STEPPERS["euler"]
    state = run.hooks.state

    def model_call(call, x, sigma, *rest):
        i = min(max(int(state.step), 0), file.steps - 1)
        for curve, shift in curves.values():
            curve.put(raw[i], raw[i + 1], shift)
        return call(x, sigma, *rest)

    run.hooks.add("model_call", model_call)
    run.note(f"{file.label}, {file.steps} steps, last step {file.scale:g} of the others, {len(found.found)} layers with a LoRA pair"
             + (f", strength {strength:g}" if strength != 1.0 else "") + "; its own sampler and steps replace the chosen ones")
