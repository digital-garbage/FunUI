"""LoRA on the server: at the load station, each picked file is matched to the model's layers and rides beside
them for this run only."""

import os
from pathlib import Path

from backend.hooks import Addition, RowSpan

from . import MAX
from .keys import Spec, match


def _read(path):
    from safetensors.torch import load_file
    try:
        return load_file(str(path), device="cpu")
    except Exception as exc:  # noqa: BLE001 -- an empty, cut short or damaged file is said by name
        raise ValueError(f"The LoRA file {os.path.basename(str(path))} cannot be read: {exc}") from None


def _meta(path) -> dict:
    """The file's own notes (safetensors metadata): a CodecOPSD LoRA says gazer = codec and its alpha."""
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt") as f:
            return dict(f.metadata() or {})
    except Exception:                                      # noqa: BLE001 -- a file with no readable notes is an ordinary LoRA
        return {}


def load(run) -> None:
    s = run.settings
    model = run.model
    components = model.components()
    family = getattr(model, "family", "")
    picked = 0
    for n in range(1, MAX + 1):
        sha = s.get(f"file_{n}") or ""
        if not sha:
            continue
        picked += 1
        strengths = {"denoiser": float(s.get(f"strength_{n}", 1.0)), "text_encoder": float(s.get(f"text_strength_{n}", 1.0))}
        if not any(strengths.values()):
            run.note(f"LoRA {n}: both strengths are 0, not applied")      # the file is not looked for: it may be gone
            continue
        path = Path(run.ctx.model_file(sha))
        name = path.name
        found = match(_read(path), components, family)
        if not found.found:
            why = (f"{found.other} of its modules are an adapter kind FunUI does not apply yet (DoRA, Tucker forms, ...)"
                   if found.other else "it is for another model, or names its layers in a way not known here")
            run.note(f"{name} matched NOTHING in this model, so it does nothing: {why}")
            continue
        stage = {"First": 1, "Second": 2}.get(str(s.get(f"stage_{n}") or "Both"))
        notes = _meta(path)
        codec = notes.get("gazer") == "codec"                  # CodecOPSD: trained to act on the reference rows only, beside codec pruning
        file_alpha = float(notes["lora_alpha"]) if codec and notes.get("lora_alpha") else None
        span = None
        if codec and components.get("denoiser") is not None:
            span = getattr(components["denoiser"], "ref_rows", None)
            if span is None:
                span = components["denoiser"].ref_rows = RowSpan()
        layers = {c: dict(m.named_modules()) for c, m in components.items() if m is not None}
        applied = {"denoiser": 0, "text_encoder": 0}
        for component, layer_name, pair in found.found:
            strength = strengths[component]
            if strength == 0:
                continue
            if isinstance(pair, Spec):
                made = pair.addition(strength, layers[component][layer_name])
                made.stage = stage if component == "denoiser" else None
                run.hooks.additions.add(layers[component][layer_name], made)
                applied[component] += 1
                continue
            alpha = pair.alpha if pair.alpha is not None else file_alpha
            scale = strength * (alpha / max(pair.down.shape[0], 1) if alpha is not None else 1.0)
            layer = layers[component][layer_name]
            made = _addition(layer, pair, scale, stage if component == "denoiser" else None)      # the prompt is read once, before the stages
            if span is not None and component == "denoiser":
                made.seq = span                                 # only the reference rows: never merged into the weights
                run.hooks.additions.add(layer, made)
            elif s.get("merge") and component == "denoiser" and stage is None and hasattr(layer, "merge_low_rank"):
                run.hooks.merges.setdefault(layer, []).append(made)        # folded into the int8 weights when the model runs (or beside the layer if it cannot be)
                run.hooks.merge_key.append((sha, strength, component))
            else:
                run.hooks.additions.add(layer, made)
            applied[component] += 1
        parts = [f"{applied['denoiser']} model weights at {strengths['denoiser']}"]
        if applied["text_encoder"] or any(c == "text_encoder" for c, _n, _p in found.found):
            parts.append(f"{applied['text_encoder']} text encoder weights at {strengths['text_encoder']}")
        if found.how != "as-is":
            parts.append(f"keys {found.how}")
        if found.dropped:
            parts.append(f"{found.dropped} left out: they do not fit this model's shapes (trained on another variant of it)")
        if found.removed:
            parts.append(f"made for the full model: its blocks are matched to this shorter one, and {found.removed} weights for blocks this model was made without are left out")
        if found.unplaced:
            parts.append(f"{found.unplaced} without a place in this model, so it is only partly applied")
        if found.other:
            parts.append(f"{found.other} of an adapter kind not applied yet")
        if span is not None:
            parts.append("a CodecOPSD file: it acts on the reference tokens only and is meant for Codec pruning")
        if stage:
            parts.append(f"set to the {'first' if stage == 1 else 'second'} stage of Two stages"
                         + (", its text encoder weights to the whole run" if applied["text_encoder"] else ""))
        run.note(f"{name} applied ({'; '.join(parts)})")
    if not picked:
        run.note("no LoRA picked")


def _addition(layer, pair, scale, stage=None) -> Addition:
    import torch
    down, up = pair.down, pair.up                          # kept in the file's own precision: the layer's dtype is made on the card, and a merge works in float32 one layer at a time
    if isinstance(layer, torch.nn.modules.conv._ConvNd):
        dims = len(layer.kernel_size)
        if down.dim() == 2:
            down = down.reshape(down.shape[0], layer.in_channels // layer.groups, *layer.kernel_size)
        if up.dim() == 2:
            up = up.reshape(*up.shape, *([1] * dims))
    else:
        down, up = down.flatten(1), up.flatten(1)
    return Addition(down, up, scale, rows=pair.rows, stage=stage)
