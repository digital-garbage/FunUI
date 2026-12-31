"""Which model a file belongs to, from the file's own header (never its name): `fits` is a list like "h3:denoiser".

A kind folder says what a file is for (diffusion_models, vae, ...), not which model it is for. The header says: the tensor names
and shapes. Only a definite answer is given: a file that cannot be read or told apart answers None, and the screens then fall
back to the folder's kind, so an odd file is never refused for being unfamiliar.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger(__name__)
H3_FAMILIES = ("h3", "h3_image")


def _meta_state(tensors: Dict[str, dict]):
    import torch
    kinds = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8,
             "I32": torch.int32, "I64": torch.int64, "F8_E4M3": getattr(torch, "float8_e4m3fn", torch.uint8)}
    return {k: torch.empty([int(n) for n in v["shape"]], dtype=kinds.get(str(v["dtype"]), torch.uint8), device="meta") for k, v in tensors.items()}


def _ltx(names: set, kind: str) -> List[str]:
    """The LTX parts a file carries: released files hold one part each, a whole checkpoint all but the text encoder."""
    def has(name, *prefixes):
        return any(p + name in names for p in ("",) + prefixes)

    out = []
    if kind in ("denoiser", "checkpoint") and has("audio_adaln_single.linear.weight", "model.diffusion_model."):
        out.append("denoiser")
    if kind in ("text_encoder", "denoiser", "checkpoint") and "text_embedding_projection.video_aggregate_embed.weight" in names:
        out.append("text_projection")
    # Gemma 3 or 4 with its tokenizer: the H3 text encoder has no norm before its feed-forward layers
    gemma4 = "tokenizer_json" in names and "model.layers.0.layer_scalar" in names \
        and "model.layers.0.per_layer_input_gate.weight" not in names
    if kind == "text_encoder" and "model.layers.0.pre_feedforward_layernorm.weight" in names and ("spiece_model" in names or gemma4):
        out.append("text_encoder")
    if kind in ("vae", "checkpoint") and has("per_channel_statistics.mean-of-means", "vae.") \
            and (has("decoder.conv_in.conv.weight", "vae.") or has("decoder.conv_in_x_t.weight", "vae.")):   # 2.3 or 2.5
        out.append("video_vae")
    if kind in ("vae", "checkpoint") and "audio_vae.per_channel_statistics.mean-of-means" in names and any(n.startswith("vocoder.") for n in names):
        out.append("audio_vae")
    return [f"ltx:{part}" for part in out]


def _h3(tensors: Dict[str, dict], meta) -> List[str]:
    from engine.models.h3 import dit
    prefix = dit.key_prefix_of(tensors)
    cfg = dit.config_from_state_dict(_meta_state({k: v for k, v in tensors.items() if k.startswith(prefix)}), meta, prefix)
    image = cfg.get("image_model") if cfg else None
    return {"minimax_h3": ["h3:denoiser"], "minimax_h3_image": ["h3_image:denoiser"]}.get(image, [])


def broken(path: Path) -> str:
    """What is wrong with the file itself, "" when it is whole."""
    from . import weights
    try:
        weights.header(path)
    except weights.WeightsError as exc:
        return str(exc)
    return ""


def fits(path: Path, kind: str) -> Optional[List[str]]:
    """["family:part", ...] this file can fill, [] when it is none of the known models' parts, None when it cannot be told."""
    from . import weights
    try:
        tensors, meta = weights.header(path)
        names = set(tensors)
        if kind == "checkpoint":
            sd15 = ("model.diffusion_model.input_blocks.0.0.weight" in names and "first_stage_model.decoder.conv_in.weight" in names
                    and any(n.startswith("cond_stage_model.") for n in names))
            return ["sd15:denoiser"] if sd15 else _ltx(names, "checkpoint") or _h3(tensors, meta)
        if kind == "corrector":
            return ["h3:corrector"] if "h3_corrector" in (meta or {}) else []
        if kind == "text_encoder":
            ltx = _ltx(names, kind)
            if ltx:
                return ltx
            return [f"{f}:text_encoder" for f in H3_FAMILIES] if "model.embed_tokens.weight" in names else []
        if kind == "vae":
            from engine.models.h3.audio_vae import AUDIO_VAE_SIGNATURE_KEY
            from engine.models.h3.vae import is_h3_vae_state_dict
            ltx = _ltx(names, kind)
            if ltx:
                return ltx
            if AUDIO_VAE_SIGNATURE_KEY in names:
                return ["h3:audio_vae"]
            if not is_h3_vae_state_dict(names):
                return []
            last = tensors.get("decoder.proj_out.weight")                  # a decoder of single pictures paints one frame, the video ones a group
            return ["h3_image:video_vae"] if last and int(last["shape"][0]) == 768 else ["h3:video_vae"]
        if kind == "denoiser":
            ltx = _ltx(names, kind)
            if ltx:
                return ltx
            return _h3(tensors, meta)
    except weights.NotAModel:
        return []
    except weights.UnfinishedFile as exc:              # still downloading, or a broken copy: offered once it is whole
        log.info("%s", exc)
        return []
    except Exception as exc:  # noqa: BLE001 -- not telling is allowed, refusing a good file is not
        log.info("could not identify %s: %s", Path(path).name, exc)
    return None
