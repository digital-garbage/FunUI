"""Server side of MiniMax H3: read the four model files, encode the prompt, denoise, decode.

Files are memory-mapped, so a model bigger than the machine's memory still runs (slowly):
the system keeps the parts in use and reads the rest again from disk.
"""

from core import log_policy

import logging
import contextlib
import io
import os
import json
import subprocess
import re
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Dict

import torch

from backend import weights
from backend import gguf_weights
from backend.quant import install_quantized
from shared.video import COLOURS, KEYFRAMES

from . import dit, motion_context
from . import sampling as S

FPS = 24
AUDIO_LATENT_FPS = 40
MAX_SIDE = 2048
SAMPLING_KEYS = {"steps": int, "sampler": str, "schedule": str, "shift": (int, float), "audio_shift": (int, float)}   # shift 0: the model's own


def frame_count(length: int) -> int:
    """Snap up to the model's 17k+5 frame grid (5, 22, 39, ... 124 ...)."""
    n = max(5, int(length))
    return n + (5 - n) % 17


def latent_shapes(width: int, height: int, length: int):
    frames = frame_count(length)
    lt = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    at = round(frames / FPS * AUDIO_LATENT_FPS)
    return frames, [torch.Size([1, 24, lt, height // 16, width // 16]), torch.Size([1, 32, 2, at])]


def _cast_and_load(model, sd, keep_stored=()):
    """Load with assign. Tensors are cast to the model's dtypes, except floating ones stored as one of
    `keep_stored` (the layers cast those at use, so no copy is made)."""
    params = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    buffers = set(dict(model.named_buffers()))                  # small tables the model reads raw: always its dtype
    sd = {k: (v.to(params[k].dtype) if k in params and v.dtype != params[k].dtype
              and (k in buffers or not (v.is_floating_point() and v.dtype in keep_stored)) else v)
          for k, v in sd.items()}
    model.load_state_dict(sd, strict=True, assign=True)
    return model.eval()


def load_denoiser(path, dtype=torch.float32):
    tensors, meta = weights.header(path)
    sd = weights.mapped(path, dit.key_prefix_of(tensors), packed=True)
    for key in [k for k in sd if k.endswith(".comfy_attention.config")]:        # a merge made in the backend carries each block's attention setting for the backend's own attention; the model here has no such tensor
        del sd[key]
    cfg = dit.config_from_state_dict(gguf_weights.logical_view(sd), meta)
    if cfg is None or cfg.pop("image_model") != "minimax_h3":
        raise ValueError(f"{Path(path).name} is not a MiniMax H3 video and sound denoiser.")
    with torch.device("meta"):
        model = dit.MiniMaxH3Model(**cfg, dtype=dtype)
    model.dropped_blocks = dit.dropped_blocks(meta)
    # the few bf16 layers (text refiner, norms, modulation) stay bf16 and are cast at use
    return _cast_and_load(model, install_quantized(model, sd, device="meta"), keep_stored=(torch.bfloat16, torch.float16))


def load_text_encoder(path):
    from .text_encoder import build_text_encoder
    sd = weights.mapped(path)
    if "model.embed_tokens.weight" not in sd:
        raise ValueError(f"{Path(path).name} is not an H3 text encoder.")
    return build_text_encoder(sd)


def load_video_vae(path, dtype=torch.float32):
    from .vae import load_h3_vae
    _, meta = weights.header(path)
    return load_h3_vae(weights.mapped(path), meta, dtype=dtype, keep_stored=True)


def load_audio_vae(path):
    from .audio_vae import load_h3_audio_vae
    return load_h3_audio_vae(weights.mapped(path))


# MXFP8 recipe, from NVIDIA's Sol-H3 (arXiv 2609.35110) as v5 used it: the attention and MLP projections of the
# middle blocks only; the first two blocks, the last three, modulation, embeddings, the output layer and the text
# refiner stay as stored (plain low-precision weights everywhere gave NaN sound).
MX_KEEP_FIRST, MX_KEEP_LAST = 2, 3
from engine.models.h3 import WEIGHTS as _DECLARED_WEIGHTS
WEIGHTS = ("stored",) + tuple(_DECLARED_WEIGHTS)
DRAFT_RANK = 32                # the low-rank part beside the fp4 draft weights (SVDQuant uses 32)


def block_count(denoiser) -> int:
    return len(getattr(denoiser, "transformer_blocks", None) or denoiser.blocks)


def block_layers(denoiser, index: int) -> list:
    """The big projections of one block, which the weight formats convert. A denoiser laid out another way than H3's names its own."""
    own = getattr(denoiser, "block_layers", None)
    return own(index) if own else [f"blocks.{index}.{part}" for part in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")]


def middle_layers(denoiser) -> list:
    return [n for i in range(MX_KEEP_FIRST, block_count(denoiser) - MX_KEEP_LAST) for n in block_layers(denoiser, i)]


def mxfp8_denoiser(denoiser, device=None) -> str:
    from backend.quant import GGUFLinear, to_mxfp8
    count = block_count(denoiser)
    names = middle_layers(denoiser)
    packed = [denoiser.get_submodule(n) for n in names]
    packed = [m for m in packed if isinstance(m, GGUFLinear)]
    before = sum(m.weight.numel() for m in packed)
    kinds = sorted({m.kind for m in packed})
    done, left = to_mxfp8(denoiser, names, device=device)
    if not done:
        return "mxfp8 was asked for, but the file is already quantized (or has too few blocks), so it runs as the file stores it (an int8 file runs as int8, not on the fp8 tensor cores)"
    after = sum(denoiser.get_submodule(n).weight.numel() + denoiser.get_submodule(n).weight_scale.numel() for n in names
                if not isinstance(denoiser.get_submodule(n), GGUFLinear) and hasattr(denoiser.get_submodule(n), "weight_scale")) if packed else 0
    repack = (f"; {len(packed)} GGUF layers ({', '.join(kinds)}) repacked to MXFP8 so they run on the FP8 tensor cores"
              + (f" ({before / 2**30:.1f} GB packed, about {after / 2**30:.1f} GB as MXFP8 on the card)" if after > before * 1.15 else "")) if packed else ""
    return (f"mxfp8: {done} layers in blocks {MX_KEEP_FIRST}-{count - MX_KEEP_LAST - 1} stored as MXFP8{repack}"
            + (f"; {left} left as they were (already quantized, or width not a multiple of 32)" if left else ""))


def fp8_denoiser(denoiser) -> str:
    """The projections of the middle blocks kept as float8 (e4m3), half the memory of bf16, widened to the input's type at every use. The first
    and last blocks stay as stored (as for MXFP8, low-precision weights there spoil the sound), and a value past float8's range is held at its edge."""
    count = block_count(denoiser)
    done = 0
    for name in middle_layers(denoiser):
        layer = denoiser.get_submodule(name)
        if layer.weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            limit = torch.finfo(torch.float8_e4m3fn).max
            layer.weight = torch.nn.Parameter(layer.weight.detach().float().clamp(-limit, limit).to(torch.float8_e4m3fn), requires_grad=False)
            done += 1
    return (f"fp8: {done} layers in blocks {MX_KEEP_FIRST}-{count - MX_KEEP_LAST - 1} stored as float8 (e4m3)" if done
            else "fp8: nothing to convert (the file is already quantized, or has too few blocks); loaded as stored")


def fp8_rot_denoiser(denoiser, device=None, draft: bool = False, rotate: bool = True) -> str:
    """The attention and MLP projections of the middle blocks as float8 with one scale per tensor, after the Hadamard rotation (an int8 file's
    layers are already rotated and are re-cut to float8 from it). With `draft`, each also gets an fp4 copy plus a rank-32 bf16 part, used only
    in the small first stage of Two stages. The first and last blocks stay as stored, as in the MXFP8 recipe."""
    from backend.quant import layer_speeds, to_fp8_rot
    count = block_count(denoiser)
    try:                                              # each format's real speed on this card, measured once at load on one middle layer
        speeds = layer_speeds(denoiser.get_submodule(block_layers(denoiser, count // 2)[-2]), device) if device is not None and count > 6 else ""
    except Exception as exc:                          # noqa: BLE001 -- the measurement is a note, never a failed load
        speeds = f"layer speed not measured ({type(exc).__name__})"
    names = middle_layers(denoiser)
    done, left = to_fp8_rot(denoiser, names, 256 if rotate else 0, device=device, draft_rank=DRAFT_RANK if draft else 0)
    denoiser.fp4_draft = bool(draft and done)
    if not done:
        return "fp8 (rotated): nothing could be converted; loaded as stored"
    if not rotate:
        return (f"fp8 (fast, no rotation): {done} layers in blocks {MX_KEEP_FIRST}-{count - MX_KEEP_LAST - 1} run as float8 with one scale per tensor"
                + (f". Speed of {speeds}" if speeds else ""))
    return (f"fp8 (rotated): {done} layers in blocks {MX_KEEP_FIRST}-{count - MX_KEEP_LAST - 1} run as float8 with one scale per tensor after a Hadamard rotation"
            + (f"; each also holds an fp4 draft with a rank-{DRAFT_RANK} bf16 part, used only in the first stage of Two stages" if draft else "")
            + (f"; {left} left as they were (width not a multiple of 16)" if left else "")
            + (f". Speed of {speeds}" if speeds else ""))


SETTLE_HEADROOM = 16 << 30            # left on the card for the other parts' work (the decoders) when the denoiser makes the card its home


def finished_bytes(denoiser) -> int:
    """What the denoiser holds once its layers are int8 (and their fp4 copies, where asked for): the size to fit on the card."""
    from backend.quant import LazyInt8Linear
    total = 0
    for m in denoiser.modules():
        if isinstance(m, LazyInt8Linear):
            n = m.out_features * m.in_features
            total += n + m.out_features * 4 + (n * 9 // 16 if m.__dict__.get("draft_wanted") else 0)
            if m.bias is not None:
                total += m.bias.numel() * m.bias.element_size()
            continue
        for t in list(m._parameters.values()) + list(m._buffers.values()):
            if t is not None:
                total += t.numel() * t.element_size()
    return total


def finish_lazy(denoiser, device, part=None, unpack: bool = True) -> int:
    """Layers still waiting for their changes become int8 now (from the file's weight, nothing to fold in), and the part's home copies and size
    are taken again from what the layers hold now. `unpack` False leaves the layers of a packed (3 to 6 bit) file as they are: they unpack at
    every call and take no more room than the file. -> how many were made."""
    from backend.quant import LazyInt8Linear, PackedInt8Linear
    from backend.memory import _home_copies, size_of
    made, sourced = 0, False
    for layer in list(denoiser.modules()):
        if isinstance(layer, PackedInt8Linear) and not unpack and not layer.__dict__.get("draft_wanted"):
            continue
        if isinstance(layer, LazyInt8Linear):
            layer.become((), device)
            made += 1
        sourced = sourced or getattr(layer, "_source", None) is not None
    if part is not None and (made or sourced):
        part.home_tensors, part.bytes = _home_copies(part.module), size_of(part.module)
    if part is not None:
        part.may_settle = not any(isinstance(m, PackedInt8Linear) for m in denoiser.modules())
    return made


def room_unpacked(memory, name, denoiser, working: int) -> bool:
    """Whether the card holds the denoiser with every packed layer unpacked to int8, beside the room a step needs."""
    return name in memory.parts and memory.can_settle(name, finished_bytes(denoiser), 0, working)


def packed_note(denoiser) -> str:
    """What to say when layers stayed packed; '' when none did."""
    from backend.quant import PackedInt8Linear
    kept = [m for m in denoiser.modules() if isinstance(m, PackedInt8Linear)]
    if not kept:
        return ""
    return (f"{len(kept)} layers stay in the file's {kept[0].packed().bits} bits to save memory and are unpacked at every step. The result is the "
            "same, a step takes a little longer")


def int8_denoiser(denoiser, device=None, lazy=False) -> str:
    """The attention and MLP projections of every block as int8 with rotation (the layout Comfy-Org ships H3 in); the timestep
    modulation, embeddings, output layers and the text refiner stay as they are."""
    from backend.quant import to_int8_rot
    names = [n for i in range(block_count(denoiser)) for n in block_layers(denoiser, i)]
    done, left = to_int8_rot(denoiser, names, 256, device=device, lazy=lazy)
    if not done:
        return "int8: nothing to convert (the file is already quantized); loaded as stored"
    return f"int8: {done} layers stored as int8 with rotation" + (f"; {left} left as they were (already quantized, or width not a multiple of 256)" if left else "")


def int8_fp4_denoiser(denoiser, device=None, lazy=False) -> str:
    """int8 everywhere (as the int8 option), and the middle blocks also hold a plain fp4 copy (no rotation, no helper part) that serves only
    the small first stage of Two stages: the full-size steps stay exactly the int8 ones."""
    from backend.quant import Int8RotLinear
    from backend.quant import LazyInt8Linear
    first = int8_denoiser(denoiser, device, lazy)
    count, done = block_count(denoiser), 0
    for name in middle_layers(denoiser):
        layer = denoiser.get_submodule(name)
        if isinstance(layer, LazyInt8Linear) and layer.in_features % 16 == 0:
            layer.draft_wanted = True                          # made with the weight, once the changes are known
            done += 1
        elif isinstance(layer, Int8RotLinear) and layer.in_features % 16 == 0:
            layer.add_fp4_draft(device)
            done += 1
    denoiser.fp4_draft = bool(done)
    return (f"{first}; {done} layers in blocks {MX_KEEP_FIRST}-{count - MX_KEEP_LAST - 1} also hold a plain fp4 copy, used only in the "
            "first stage of Two stages")


def convert_weights(denoiser, weights: str, device=None, lazy: bool = False) -> str:
    """The loader's weight format put on a denoiser. -> what was done, in words. `lazy`: int8 layers are made later, once the run knows
    the changes to fold into them."""
    return (mxfp8_denoiser(denoiser, device) if weights == "mxfp8"
            else int8_denoiser(denoiser, device, lazy) if weights == "int8"
            else int8_fp4_denoiser(denoiser, device, lazy) if weights == "int8_fp4"
            else fp8_denoiser(denoiser) if weights == "fp8"
            else fp8_rot_denoiser(denoiser, device, draft=weights == "fp8_rot_fp4") if weights.startswith("fp8_rot")
            else fp8_rot_denoiser(denoiser, device, rotate=False) if weights == "fp8_fast" else "")


def slow_weights(weights: str, device) -> list:
    """What to say for a format this card has no fast kernels for. It still runs, on the plain path: said, never refused."""
    from backend.quant import fp4_fast, fp8_rot_fast, mxfp8_fast
    slow = []
    from backend.quant import kitchen
    if weights.startswith("int8") and torch.device(device).type == "cuda" and not hasattr(kitchen(), "int8_linear"):
        slow.append("SLOWER than usual: the kernel package (comfy-kitchen) is missing or too old on the backend, so int8 weights run on plain steps")
    if (weights.startswith("fp8_rot") or weights == "fp8_fast") and not fp8_rot_fast(device):
        slow.append(f"{weights} weights have fast kernels only on NVIDIA Blackwell cards; on {device} they run on the plain path, which is slower")
    if weights in ("fp8_rot_fp4", "int8_fp4") and not fp4_fast(device):
        slow.append("the fp4 first stage has fast kernels only on NVIDIA Blackwell cards with the kernel package installed; here it runs on the plain path, which is slower")
    if weights == "mxfp8" and not mxfp8_fast(device):
        slow.append(f"mxfp8 weights have fast kernels only on NVIDIA Blackwell cards; on {device} they run on the plain path, which is slower")
    return slow


class H3:
    """The four parts, read from their files. Only small pieces are copied into memory (the
    denoiser's few bf16 layers as float32, the audio decoder); everything big stays file-backed,
    so the system can drop and re-read it when memory is short."""

    def __init__(self, files: Dict[str, Path], dtype=torch.float32, weights: str = "stored", device=None, check=lambda: None):
        """`check` runs between the parts and raises when the run was stopped: a slow disk takes minutes for all four."""
        from .tokenizer import H3Tokenizer
        self.text_encoder = load_text_encoder(files["text_encoder"])
        check()
        self.tokenizer = H3Tokenizer()
        self.denoiser = load_denoiser(files["denoiser"], dtype)
        check()
        self.weights_note = convert_weights(self.denoiser, weights, device, lazy=True)
        check()
        # the video decoder works in float32 on a CPU and fp16 on a GPU, as ComfyUI picks
        self.video_vae, self.video_info = load_video_vae(
            files["video_vae"], torch.float32 if dtype == torch.float32 else torch.float16)
        check()
        self.audio_vae = load_audio_vae(files["audio_vae"])
        self.sampling = S.ModelSamplingAV(shift=self.denoiser.sigma_shift_video, audio_shift=self.denoiser.sigma_shift_audio)

    family = "h3"
    reading = "once"                   # how the prompt is read, set for each run (Text reading)

    def parts(self) -> Dict[str, torch.nn.Module]:
        return {"h3.text": self.text_encoder, "h3.dit": self.denoiser,
                "h3.vae": self.video_vae, "h3.audio": self.audio_vae}

    def components(self) -> Dict[str, torch.nn.Module]:
        """The parts a feature module may aim at, by their role, named as their files name their weights."""
        return {"denoiser": self.denoiser, "text_encoder": self.text_encoder}

    def load_video_decoder(self, path):
        """Another video VAE file, for the decode only: (vae, info). Works in the main VAE's dtype."""
        dtype = getattr(self.video_vae, "compute_dtype", None) or next(self.video_vae.parameters()).dtype
        vae, info = load_video_vae(path, dtype)
        if info.kind not in ("video", "sol_video", "crisp_video") or getattr(vae, "decoder", None) is None:
            raise ValueError(f"{Path(path).name} has no video decoder that fits MiniMax H3.")
        return vae, info

    def encode(self, prompt: str, precision: str = "fp32", images=(), ref_items=None):
        """fp32 matches ComfyUI exactly; bf16 and fp16 are faster and lighter, a little less exact.
        int8 files keep their int8 weights whatever is picked."""
        self.text_encoder.compute_dtype = TEXT_PRECISIONS[precision]
        with torch.no_grad():
            return self.text_encoder.encode(self.tokenizer, prompt, images=list(images), ref_items=ref_items,
                                            between=READINGS.get(self.reading), at_once=self.reading == "at_once")

    def encode_video_frames(self, frames, device):
        """Frames [N, H, W, 3] in 0..1 as a clip latent [1, 24, T, h, w] (reference pictures and clips)."""
        x = (frames[..., :3].float() * 2 - 1).movedim(-1, 1).movedim(0, 1).unsqueeze(0)      # [1, 3, N, H, W]
        with torch.no_grad():
            return self.video_vae.encode(x.to(device), device).cpu()

    def encode_sound(self, wave, device):
        """Stereo sound [1, 2, L] at 32 kHz as an audio latent [1, 32, 2, T]."""
        with torch.no_grad():
            return self.audio_vae.encode(wave.to(device=device, dtype=next(self.audio_vae.parameters()).dtype)).cpu()

    def encode_picture(self, image, device):
        """A picture [1, H, W, 3] in 0..1 as the condition latent of a pinned frame (what the video VAE makes of one frame)."""
        x = (image[..., :3].float() * 2 - 1).movedim(-1, 1).unsqueeze(2)         # [1, 3, 1, H, W]
        with torch.no_grad():
            return self.video_vae.encode(x.to(device), device).cpu()

    def read_clean(self, cond, video, audio, device, run_hooks=None, state=None, refs=None, sampling=None, layout_extra=None):
        """One model call on a finished chunk at the clean end (Mix Forcing's commit): what matters is what the attention hooks keep."""
        ms = sampling or self.sampling
        text = self.denoiser.preprocess_text_embeds(cond.embeds.to(device=device, dtype=self.denoiser.dtype or torch.float32))
        held_refs = [{k: (v.to(device, dtype=torch.float32) if torch.is_tensor(v) else v) for k, v in r.items()} for r in (refs or [])]
        payload = dit.make_payload(refs=held_refs or None, text_token_tags=cond.token_tags.to(device), seed=0, audio_scale=ms.audio_scale)
        payload.update(layout_extra or {})
        extra = {}
        if run_hooks is not None and run_hooks.has("attention"):
            from backend import attention as attention_providers
            extra["attend"] = run_hooks.wrap("attention", attention_providers.function("sdpa"))
        if state is not None:
            state.payload = payload
        with torch.no_grad():
            self.denoiser(video.to(device), audio.to(device), 0.0, text, payload, sigma_shift_video=ms.shift, sigma_shift_audio=ms.audio_shift, **extra)

    def denoise(self, cond, shapes, seed: int, sigmas: torch.Tensor, stepper, hooks, device, wrap=None, state=None,
                run_hooks=None, stages=None, note=None, keyframes=None, noise_edit=None, seed_search=None, stepper_wrap=None, refs=None, refs_first=None, sampling=None, layout_extra=None,
                cancel=None, motion=None, learn=True):
        """`cancel`: a callable that raises when the run is stopped, called between two blocks of the model.
        `learn`: False when the answer is thrown away, so nothing is measured on it."""
        self.denoiser.cancel_check = cancel
        try:
            v, a = self._denoise(cond, shapes, seed, sigmas, stepper, hooks, device, wrap=wrap, state=state, run_hooks=run_hooks, stages=stages, note=note,
                                 keyframes=keyframes, noise_edit=noise_edit, seed_search=seed_search, stepper_wrap=stepper_wrap, refs=refs, refs_first=refs_first,
                                 sampling=sampling, layout_extra=layout_extra, motion=motion)
        finally:
            self.denoiser.cancel_check = None
        if learn and not getattr(stages, "c2s", False):
            _learn_spectrum(v)                                 # never from Gradual detail's own output: its errors would steer its next plan
        return v, a

    def _denoise(self, cond, shapes, seed: int, sigmas: torch.Tensor, stepper, hooks, device, wrap=None, state=None,
                 run_hooks=None, stages=None, note=None, keyframes=None, noise_edit=None, seed_search=None, stepper_wrap=None, refs=None, refs_first=None, sampling=None, layout_extra=None, motion=None):
        """Flow sampling of the packed video+audio latent; returns (video, audio) latents.

        `stages` (from the Two stages module): the first steps on a smaller grid, the clean guess enlarged, the rest at
        the full size. The step hooks and the run state count the steps of both stages as one run."""
        from backend.hooks import UNSPLIT
        ms = sampling or self.sampling                         # a module may bring its own flow shifts (pi-H3)
        wrap_stepper = stepper_wrap or (lambda fn: fn)         # a module may replace or wrap the step loop (Turbo sampler)
        scale = ms.audio_scale
        gen = torch.manual_seed(seed)
        noise = [torch.randn(s, generator=gen) for s in shapes]          # as ComfyUI does for a video+audio latent
        self.denoiser.probes, self.denoiser._probe_sig = None, None      # the first call at each size of this run is timed part by part
        text = self.denoiser.preprocess_text_embeds(cond.embeds.to(device=device, dtype=self.denoiser.dtype or torch.float32))
        pins = [{"resolved_frame_index": k["index"],
                 **({"latent": k["latent"].to(device, dtype=torch.float32)} if k.get("latent") is not None else {}),     # a pin may be sound only (Streaming)
                 **({"phase": k["phase"]} if k.get("phase") else {}),                                                    # or a block cut after its first latent frame
                 **({"audio_latent": k["audio_latent"].to(device, dtype=torch.float32)} if k.get("audio_latent") is not None else {})} for k in (keyframes or [])]
        held_refs = [{k: (v.to(device, dtype=torch.float32) if torch.is_tensor(v) else v) for k, v in r.items()} for r in (refs or [])]
        payload = dit.make_payload(keyframes=pins or None, refs=held_refs or None, text_token_tags=cond.token_tags.to(device), seed=seed, audio_scale=scale)
        payload.update(layout_extra or {})                              # Mix Forcing streaming: the chunk's place on the timeline, fixed reference times

        extra = {}
        provider = getattr(state, "attention", "sdpa")
        if run_hooks is not None and (run_hooks.has("attention") or provider != "sdpa"):
            from backend import attention as attention_providers
            extra["attend"] = run_hooks.wrap("attention", attention_providers.function(provider))
        if run_hooks is not None and run_hooks.has("block"):
            extra["block"] = [lambda i, x, inner: run_hooks.wrap_block(i, inner)(x)]

        switched = {}                                      # a stage's payload -> the same for the other text of a module that switches

        def run_stage(shp, x, sig, step_fn, step_hooks, payload=payload, on_call=None):
            if state is not None:
                state.payload = payload  # Resized pins and references give this stage its own block row layout.
                state.stage_sigmas = sig
            step_hooks = {**step_hooks, "sampling": ms, "seed": seed}          # fresh-noise samplers draw from the job's seed
            held, masks = motion_context.for_stage(motion, shp, x, scale) if motion is not None else (None, {})
            if held is not None:
                x, _ = S.pack_latents(motion_context.hold(S.unpack_latents(x, shp), held))

            def denoise(xp, sigma):
                if on_call is not None:
                    on_call(float(sigma.reshape(-1)[0]))                    # Coarse-to-Sparse: the attention window of this noise level
                xv, xa = S.unpack_latents(xp, shp)
                if held is not None:
                    audio_factor = 1.0
                    if held[1] is not None and scale != 1.0:
                        sigma_v = sigma.reshape(-1)[0].clamp(min=1e-6)
                        sigma_a = S.time_shift_sigma(sigma_v, ms.shift, ms.audio_shift)
                        audio_factor = ((sigma_v / sigma_a) / scale).to(xa)
                    xv, xa = motion_context.hold((xv, xa), held, audio_factor)
                words, read = text, payload
                other = None
                if run_hooks is not None and run_hooks.text_switch is not None and state is not None:
                    other = run_hooks.text_switch(state.step, state.steps, cond.embeds)     # another whole text for this step
                if other is not None:
                    words = self.denoiser.preprocess_text_embeds(other[0].to(device=device, dtype=self.denoiser.dtype or torch.float32))
                    if id(payload) not in switched:                     # its own row layout: the other text may be longer or shorter
                        switched[id(payload)] = {**{k: v for k, v in payload.items() if k != "layout"}, "text_token_tags": other[1].to(device)}
                    read = switched[id(payload)]
                given = cond.embeds
                more = run_hooks.text_more(given) if other is None and run_hooks is not None and run_hooks.text_more is not None else None
                if more is not None:                                # the prompt with rows behind it: everything that works on the prompt's words goes on doing so
                    given = more[0]
                    key = (id(payload), "more")
                    if key not in switched:
                        switched[key] = {**{k: v for k, v in payload.items() if k != "layout"}, "text_token_tags": more[1].to(device)}
                    read = switched[key]
                    if not run_hooks.text_edits:
                        words = self.denoiser.preprocess_text_embeds(given.to(device=device, dtype=self.denoiser.dtype or torch.float32))
                if state is not None:
                    state.payload = read
                if other is None and run_hooks is not None and run_hooks.text_edits:       # a module changes the words the model reads (Taste prompt nudge, ...)
                    edited = given.to(device=device, dtype=self.denoiser.dtype or torch.float32)
                    for edit in run_hooks.text_edits:
                        edited = edit(edited)
                    words = self.denoiser.preprocess_text_embeds(edited)
                interpret = getattr(run_hooks, "interpret", None)
                if interpret is not None:
                    words = interpret(words, other is None)
                adapt = getattr(run_hooks, "motion_adapter", None)
                if adapt is not None:
                    xv = adapt(xv, held[0].shape[2] if held is not None else 0)
                    read["motion_block"] = adapt.block
                try:
                    out, _ = S.pack_latents(self.denoiser(xv, xa, float(sigma.reshape(-1)[0]), words, read,
                                                          sigma_shift_video=ms.shift, sigma_shift_audio=ms.audio_shift, **masks, **extra))
                finally:
                    if adapt is not None:
                        read.pop("motion_block", None)
                guess = ms.calculate_denoised(sigma.reshape(-1)[:1], out, xp)
                if held is not None:
                    guess, _ = S.pack_latents(motion_context.hold(S.unpack_latents(guess, shp), held))
                if adapt is not None:
                    adapt.prediction(S.unpack_latents(guess, shp)[0])
                return guess

            def video_of(packed):
                parts = S.unpack_latents(packed, shp)
                return parts[0], lambda v: S.pack_latents([v, *parts[1:]])[0]

            if state is not None:
                state.video_of = video_of
            if state is None or step_hooks.get("video_of") is None:
                step_hooks["video_of"] = video_of
            if wrap is not None:
                denoise, step_fn = wrap("model_call", denoise), wrap("loop", step_fn)
            with torch.no_grad():
                result = step_fn(denoise, x, sig.to(device), step_hooks)
                if held is not None:
                    result, _ = S.pack_latents(motion_context.hold(S.unpack_latents(result, shp), held))
                return result

        plan = None
        if stages is not None:
            plan = stages.plan(sigmas, shapes[0][-2], shapes[0][-1], ms, frames=shapes[0][2])
            if isinstance(plan, str):
                if note:
                    note(f"Two stages not used this time: {plan}")
                plan = None
                unsplit = getattr(stages, "unsplit", None)          # Streaming's Steps per chunk: the count of a chunk that is not split after all
                if unsplit is not None:
                    sigmas = unsplit(sigmas)
                    if state is not None:
                        state.steps = len(sigmas) - 1
            if plan is None and note and run_hooks is not None and any(a.stage for items in run_hooks.additions.by_layer.values() for a in items):
                note("the run is not split, so a LoRA set to one stage works in the whole run")
        depth, (h1, w1) = (plan.get("first_t", shapes[0][2]), plan["grid"]) if plan else (shapes[0][2], shapes[0][-2:])
        drawn = {}

        def opening(parts):
            """The noise the run starts from: a crop at the size of its first step (a resize would smooth it), then what a module makes of it
            (Shot memory). The edit sees the grid it is for, so a layout is planted whole and not cut."""
            drawn["full"] = parts
            if plan:
                parts = [parts[0][:, :, :depth, :h1, :w1].contiguous(), *parts[1:]]
            return parts if noise_edit is None else noise_edit(parts)

        if seed_search is not None:
            # A module may try other seeds for ONE step each and keep the noise it likes (First-step seed search): `probe` gives
            # the first step's clean picture guess for a candidate noise, as the model call of the stage that starts the run.
            sigma0 = (plan["sigmas"] if plan.get("c2s") else plan["first"])[:1] if plan else sigmas[:1]
            shp0 = [torch.Size([*shapes[0][:2], depth, h1, w1]), shapes[1]]

            def probe(candidate):
                packed, _ = S.pack_latents(candidate)
                xs = ms.noise_scaling(sigma0, packed, torch.zeros_like(packed)).to(device)
                was = state.probing if state is not None else False
                if state is not None:
                    state.probing = True
                    step_was, state.step = state.step, 0
                stage_was = run_hooks.additions.current if run_hooks is not None else None
                if run_hooks is not None:
                    run_hooks.additions.current = 1 if plan else UNSPLIT              # judged with the LoRAs of the stage that will use the noise
                try:
                    with torch.no_grad():
                        xv, xa = S.unpack_latents(xs, shp0)
                        words = self.denoiser.preprocess_text_embeds(cond.embeds.to(device=device, dtype=self.denoiser.dtype or torch.float32))
                        call = lambda xp, sigma: ms.calculate_denoised(
                            sigma.reshape(-1)[:1], S.pack_latents(self.denoiser(
                                *S.unpack_latents(xp, shp0), float(sigma.reshape(-1)[0]), words, payload,
                                sigma_shift_video=ms.shift, sigma_shift_audio=ms.audio_shift, **extra))[0], xp)
                        if wrap is not None:
                            call = wrap("model_call", call)
                            if state is not None:
                                state.video_of = lambda packed_x: (S.unpack_latents(packed_x, shp0)[0],
                                                                   lambda v: S.pack_latents([v, *S.unpack_latents(packed_x, shp0)[1:]])[0])
                        out = call(xs, sigma0.to(device))
                finally:
                    if run_hooks is not None:
                        run_hooks.additions.current = stage_was
                    if state is not None:
                        state.probing, state.step = was, step_was
                return S.unpack_latents(out, shp0)[0].detach().cpu()

            start = seed_search(noise, opening, probe)
        else:
            start = opening(noise)
        noise = drawn["full"]                                            # what the full size takes at a hand-over: the seed's own noise
        if plan is None:
            noise_p, _ = S.pack_latents(start)
            x = ms.noise_scaling(sigmas[:1], noise_p, torch.zeros_like(noise_p)).to(device)
            if run_hooks is not None:
                run_hooks.additions.current = UNSPLIT
            try:
                x = run_stage(shapes, x, sigmas, wrap_stepper(stepper), {**(hooks or {}), "stage": (0, len(sigmas) - 1, True)})
            finally:
                if run_hooks is not None:
                    run_hooks.additions.current = None
            v, a = S.unpack_latents(x.cpu(), shapes)
            return v, S.scale_audio(a, 1.0 / scale)

        if plan.get("c2s"):
            return self._c2s(plan, stages, shapes, start, seed, pins, refs, refs_first, cond, scale, device, hooks, state, run_hooks, extra,
                             run_stage, wrap_stepper, stepper, note, payload, ms)

        first, second = plan["first"], plan["second"]
        steppe = bool(plan.get("steppe"))                     # the whole schedule runs small and a Steppe network enlarges it: no second stage

        def stage_to(n):                                    # a LoRA set for one stage rides only while that stage runs
            if run_hooks is not None:
                run_hooks.additions.current = n
        n1 = len(first) - 1
        if state is not None:
            state.steps = n1 + (0 if steppe else len(second) - 1)
        small = [torch.Size([*shapes[0][:3], h1, w1]), shapes[1]]
        small_noise, _ = S.pack_latents(start)
        seen = {}

        def keep(i, x, d0):
            seen["x0"] = d0
        total = n1 + (0 if steppe else len(second) - 1)
        hooks1 = {"video_of": (hooks or {}).get("video_of"), "state": (hooks or {}).get("state"), "stage": (0, total, steppe),
                  "step_before": list((hooks or {}).get("step_before", ())),
                  "step_after": list((hooks or {}).get("step_after", ())) + [keep]}
        x = ms.noise_scaling(first[:1], small_noise, torch.zeros_like(small_noise)).to(device)
        if note:
            note(f"first {n1} step(s) at latent {h1}x{w1} instead of {shapes[0][-2]}x{shapes[0][-1]}, "
                 + ("then a Steppe network enlarges it" if steppe else f"then {len(second) - 1} at the full size"))
        small_payload = payload
        if pins or refs_first:                     # a pin is packed as rows of its own grid: it follows the stage's grid; the pictures of the references shrink with it
            held_small = [{k: (v.to(device, dtype=torch.float32) if torch.is_tensor(v) else v) for k, v in r.items()} for r in (refs_first or refs or [])]
            small_payload = dit.make_payload(keyframes=fit_pins(pins, h1, w1) if pins else None, refs=held_small or None,
                                             text_token_tags=cond.token_tags.to(device), seed=seed, audio_scale=scale)
            for key in ("target_shift", "fix_t"):                # where a streamed chunk stands on the timeline is the same at every size
                if key in payload:
                    small_payload[key] = payload[key]
        stage_to(1)
        from backend.quant import draft_stage
        with draft_stage(getattr(self.denoiser, "fp4_draft", False) and not steppe):      # the fp4 draft weights, if loaded, serve the small first stage only (not when it is the whole run)
            got = run_stage(small, x, first, wrap_stepper(stepper), hooks1, small_payload)
        if steppe:
            stage_to(None)
            if note and run_hooks is not None and any(a.stage == 2 for items in run_hooks.additions.by_layer.values() for a in items):
                note("a LoRA set to the second stage was not used: Steppe enlarges the clip, so there is no second stage")
            v, a = S.unpack_latents(got.cpu(), small)
            return v, S.scale_audio(a, 1.0 / scale)
        if "x0" not in seen:
            raise RuntimeError("The first stage gave no clean guess to hand over.")
        import time as _time
        t0 = _time.perf_counter()
        if getattr(stages, "spectral", False) and float(first[-1]) > 0:
            # SPEED's hand-over: the noisy state itself grows (its spectrum in the low corner, fresh noise in the new frequencies at the
            # current level, rescaled), and the full size starts at the matching higher noise level instead of a backed-up one
            from engine.modules.two_stage import c2s
            gen = torch.Generator().manual_seed(seed + 7919)
            video, audio = S.unpack_latents(got.float().cpu(), small)
            t1 = _time.perf_counter()
            at = float(first[-1])
            grown, at_new = c2s.expand(video, (shapes[0][2], shapes[0][-2], shapes[0][-1]), at, gen)
            audio = c2s.renoise(audio, at, at_new, gen)
            t2 = _time.perf_counter()
            if plan.get("balanced_tail"):
                from backend.sampling.schedules import h3_balanced
                second = h3_balanced(ms, len(second) - 1, at_new)
            else:
                second = second.clone()
                second[0] = at_new
            x, _ = S.pack_latents([grown.to(got.dtype), audio.to(got.dtype)])
            x = x.to(device)
            seen.pop("x0", None)
            if note:
                note(f"spectral hand-over at noise level {at:.3f}: the full size starts at {at_new:.3f} (spectral sets this itself, in place of the back-up setting)")
        else:
            video, audio = S.unpack_latents(seen.pop("x0").cpu(), small)
            t1 = _time.perf_counter()
            enlarged = stages.enlarge(video.float(), shapes[0][-2], shapes[0][-1])
            t2 = _time.perf_counter()
            handed, _ = S.pack_latents([enlarged.to(video.dtype), audio])
            noise_p, _ = S.pack_latents(noise)
            x = ms.noise_scaling(second[:1], noise_p, handed).to(device)
        if note:
            note(f"stage change: {_time.perf_counter() - t0:.1f} s in the hand-over (wait for the card and copy {t1 - t0:.1f} s, enlarge {t2 - t1:.1f} s)")
        shift = lambda fns: [(lambda f: (lambda i, *a: f(i + n1, *a)))(f) for f in fns]
        hooks2 = {k: shift((hooks or {}).get(k, ())) for k in ("step_before", "step_after")}
        hooks2["video_of"] = (hooks or {}).get("video_of")
        hooks2["state"], hooks2["stage"] = (hooks or {}).get("state"), (n1, total, True)
        stage_to(2)
        ends = [_time.perf_counter()]
        hooks2["step_after"] = list(hooks2["step_after"]) + [lambda i, x_, d_: ends.append(_time.perf_counter())]
        try:
            x = run_stage(shapes, x, second, wrap_stepper(stages.stepper(stepper)), hooks2)
            if note and len(ends) > 2:
                gaps = [b - a for a, b in zip(ends, ends[1:])]
                rest = sorted(gaps[1:])[len(gaps[1:]) // 2]
                note(f"first step at the full size took {gaps[0]:.1f} s, the others about {rest:.1f} s (the difference is shape-specific set-up: kernels, plans)")
            for probe in getattr(self.denoiser, "probes", None) or []:
                note(_probe_line(probe))
        finally:
            stage_to(None)
        v, a = S.unpack_latents(x.cpu(), shapes)
        return v, S.scale_audio(a, 1.0 / scale)

    def _c2s(self, plan, stages, shapes, start, seed, pins, refs, refs_first, cond, scale, device, hooks, state, run_hooks, extra,
             run_stage, wrap_stepper, stepper, note, payload, ms):
        """Coarse-to-Sparse (C2S): every step on its own grid (fewer latent frames and a smaller picture early, from the model's spectrum),
        the noisy state grown by SPEED's spectral hand-over whenever the grid grows, and attention limited to a window that shrinks as the
        noise falls. Steps on one grid run together as one stage of the sampler."""
        import time as _time
        from backend.quant import draft_stage
        from engine.modules.two_stage import c2s, window as W
        ms_sigmas, grids = plan["sigmas"], plan["grids"]
        full = (shapes[0][2], shapes[0][-2], shapes[0][-1])
        total = len(grids)
        lowest = (min(g[0] for g in grids) if stages.frames else full[0], c2s.even_up(stages.lowest * full[1], full[1]),
                  c2s.even_up(stages.lowest * full[2], full[2]))
        gen = torch.Generator().manual_seed(seed + 7919)
        runs = []                                             # (grid, first step, last step + 1)
        for i, g in enumerate(grids):
            if runs and runs[-1][0] == g:
                runs[-1][2] = i + 1
            else:
                runs.append([g, i, i + 1])
        if state is not None:
            state.steps = total
        inner = extra.get("attend")
        now = {"win": None, "grid": None, "layout": None, "seen": {}}

        from backend import attention as attention_providers
        usual = attention_providers.function(getattr(state, "attention", "sdpa"))

        def in_window(q, k, v, info):
            win, layout = now["win"], info.get("layout")
            if not info.get("windowed") or now.get("broken") or q.shape[2] != k.shape[2]:
                return usual(q, k, v, info)
            try:
                return W.attend(q, k, v, layout, win)
            except Exception as exc:                          # noqa: BLE001 -- a kernel this card or build cannot run costs the window, not the run
                if "OutOfMemory" in type(exc).__name__:
                    return usual(q, k, v, info)           # a full card is not a broken kernel: the window is tried again next call
                now["broken"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                if note:
                    note(f"the attention window could not run ({now['broken']}); the rest of this run uses the usual attention")
                return usual(q, k, v, info)

        # The window is the innermost attention: every hook changes the queries and keys before it, as in any other step.
        hooked = in_window if run_hooks is None else run_hooks.wrap("attention", in_window)

        def attend(q, k, v, info):
            layout = info.get("layout")
            sizes = None if layout is None else (layout.signature[1], layout.signature[2] // 2, layout.signature[3] // 2)
            if layout is None or W.covers(now["win"], sizes) or now.get("broken"):
                return (inner or usual)(q, k, v, info)
            return hooked(q, k, v, {**info, "windowed": True})

        def on_call(sigma):
            now["win"] = stages.window(sigma, now["grid"], full, lowest)
            if now["win"] is not None:
                now["seen"].setdefault(now["grid"], set()).add(now["win"])

        if stages.windowed:
            extra["attend"] = attend                          # the stage's model calls read `extra`

        def stage_to(n):
            if run_hooks is not None:
                run_hooks.additions.current = n
        x, _ = S.pack_latents(start)
        from engine.models.h3 import dit
        x = ms.noise_scaling(ms_sigmas[:1], x, torch.zeros_like(x)).to(device)
        handed = []
        try:
            for n, (grid, a, b) in enumerate(runs):
                sig = ms_sigmas[a:b + 1].clone()
                if n > 0:
                    prev = runs[n - 1][0]
                    began = _time.perf_counter()
                    at = float(ms_sigmas[a])
                    shp_prev = [torch.Size([*shapes[0][:2], *prev]), shapes[1]]
                    video, audio = S.unpack_latents(x.float().cpu(), shp_prev)
                    grown, at_new = c2s.expand(video, grid, at, gen)
                    audio = c2s.renoise(audio, at, at_new, gen)
                    x, _ = S.pack_latents([grown, audio])
                    x = x.to(device=device, dtype=torch.float32)
                    sig[0] = at_new
                    handed.append(f"{'x'.join(map(str, prev))} to {'x'.join(map(str, grid))} at {at:.3f} (now {at_new:.3f}, {_time.perf_counter() - began:.1f} s)")
                shp = [torch.Size([*shapes[0][:2], *grid]), shapes[1]]
                small = grid[1:] != full[1:]
                use = payload
                if small or grid[0] != full[0]:
                    held = [{k_: (v_.to(device, dtype=torch.float32) if torch.is_tensor(v_) else v_) for k_, v_ in r.items()}
                            for r in ((refs_first or refs or []) if small else (refs or []))]
                    use = dit.make_payload(keyframes=fit_pins(pins, grid[1], grid[2]) if pins and small else (pins or None), refs=held or None,
                                           text_token_tags=cond.token_tags.to(device), seed=seed, audio_scale=scale)
                    for key in ("target_shift", "fix_t"):
                        if key in payload:
                            use[key] = payload[key]
                    use["full_t"] = full[0]
                shift = (lambda a0: (lambda fns: [(lambda f: (lambda i, *z: f(i + a0, *z)))(f) for f in fns]))(a)
                step_hooks = {k_: shift((hooks or {}).get(k_, ())) for k_ in ("step_before", "step_after")}
                step_hooks["video_of"] = (hooks or {}).get("video_of")
                step_hooks["state"], step_hooks["stage"] = (hooks or {}).get("state"), (a, total, n == len(runs) - 1)
                now["grid"] = grid
                stage_to(1 if small else 2)
                with draft_stage(getattr(self.denoiser, "fp4_draft", False) and small):
                    x = run_stage(shp, x, sig, wrap_stepper(stepper), step_hooks, use, on_call=on_call)
        finally:
            stage_to(None)
            if inner is None:
                extra.pop("attend", None)
            else:
                extra["attend"] = inner
        if note:
            if handed:
                note("spectral hand-overs: " + "; ".join(handed))
            if now["seen"]:
                note("attention windows (frames x rows x columns of tokens): " + "; ".join(
                    f"{'x'.join(map(str, g))}: " + ", ".join("x".join(map(str, wv)) for wv in sorted(ws)) for g, ws in now["seen"].items()))
            for probe in getattr(self.denoiser, "probes", None) or []:
                note(_probe_line(probe))
        v, a_ = S.unpack_latents(x.cpu(), [torch.Size([*shapes[0][:2], *runs[-1][0]]), shapes[1]])
        if tuple(v.shape[2:]) != full:
            raise RuntimeError(f"Coarse-to-Sparse ended on the grid {tuple(v.shape[2:])}, not the full {full}.")
        return v, S.scale_audio(a_, 1.0 / scale)

    def decode(self, video, audio, decoder=None, pixels=None):
        """`decoder`: (vae, info) of a decode-only VAE (Sol-H3-VAE, say) used instead of the main one. `pixels`: [F, H, W, 3] a module made
        itself (DWD): the video VAE is skipped."""
        frames = self.decode_video(video, decoder=decoder, pixels=pixels)
        return frames, self.decode_sound(audio)

    def decode_video(self, video, decoder=None, pixels=None):
        """Latents [1, 24, T, h, w] as frames [F, H, W, 3] in 0..1 on the CPU."""
        from .vae import decode_latents
        vae, info = decoder or (self.video_vae, self.video_info)
        with torch.no_grad():
            frames = pixels if pixels is not None else decode_latents(vae, info, video.to(next(vae.parameters()).device))
        return frames.reshape(-1, *frames.shape[-3:]).cpu()

    def decode_sound(self, audio):
        """Audio latents [1, 32, 2, A] as a stereo wave [2, L] in -1..1 on the CPU."""
        with torch.no_grad():
            sound = self.audio_vae.decode(audio.float().to(next(self.audio_vae.parameters()).device))[0].clamp(-1, 1)
        return sound.cpu()


def _learn_spectrum(video) -> None:
    """Every finished H3 video adds its latent's power spectrum to the running fit Coarse-to-Sparse plans from (four numbers kept, nothing
    of the picture). A failure here costs nothing but the measurement."""
    try:
        if video is not None and video.dim() == 5 and video.shape[2] >= 4 and min(video.shape[-2:]) >= 8:
            from engine.modules.two_stage import c2s
            c2s.remember(video)
    except Exception:                                    # noqa: BLE001 -- a measurement, never the run
        import logging
        logging.getLogger(__name__).warning("the spectrum of this run was not measured", exc_info=True)


def fit_pins(pins, h, w):
    """The pinned frames' latents [1, C, 1, h0, w0] brought to the grid (h, w): a pin is packed as rows of its own grid."""
    import torch.nn.functional as F
    return [k if k.get("latent") is None else {**k, "latent": F.interpolate(k["latent"].movedim(2, 1).reshape(-1, *k["latent"].shape[1:2], *k["latent"].shape[-2:]),
                                          size=(h, w), mode="bicubic", align_corners=False)
             .reshape(k["latent"].shape[0], k["latent"].shape[2], k["latent"].shape[1], h, w).movedim(1, 2)} for k in pins]


def sampling_settings(manifest, free=False) -> dict:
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
    for key in ("shift", "audio_shift"):
        if not (0 <= values[key] <= 100):
            raise ValueError(f"The {key.replace('_', ' ')} must be 0 (the model's own) or a number up to 100.")
    if not (1 <= values["steps"] <= (10000 if free else 200)):
        raise ValueError(f"Steps must be between 1 and {10000 if free else 200}.")
    if values["sampler"] not in steppers.STEPPERS:
        raise ValueError(f"MiniMax H3 has no sampler {values['sampler']!r}.")
    if values["schedule"] not in schedules.SCHEDULES:
        raise ValueError(f"MiniMax H3 has no schedule {values['schedule']!r}.")
    return values


TEXT_PRECISIONS = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
TEXT_WORKING = 1 << 30
# What stands between two readings of the prompt. The first reading and this text are dropped: the video model gets the rows of the second.
READINGS = {"twice": "\n",
            "imagine": "\nImagine this scene as real life. Think of everything that naturally happens around the action: how bodies, objects, "
                       "light, weather and sound react to it.\n"}
# Measured on a 96 GB card (bf16, 2026-11-30): sampling used about 125 KB a video token beyond the weights at
# 992x576 and 1280x768 alike. The estimate keeps a margin, so as many blocks stay resident as truly fit.
WORKING_PER_TOKEN = 192 << 10
WORKING_BASE = 1 << 30


def denoise_working(shapes) -> int:
    _b, _c, t, h, w = shapes[0]
    return WORKING_BASE + t * (h // 2) * (w // 2) * WORKING_PER_TOKEN


def _host(label: str) -> str:
    """This process's memory in host RAM and what the machine still has free, as a short phrase for the log ('' where it cannot be read)."""
    try:
        import psutil
        return f" ({label}: this process {psutil.Process().memory_info().rss / 2 ** 30:.0f} GiB, {psutil.virtual_memory().available / 2 ** 30:.0f} GiB free)"
    except Exception:  # noqa: BLE001
        return ""


def _say(ctx, text: str, compact: str = "") -> None:
    """A line for the backend's log (a context that has no log line is fine: tests). Each line also marks where a stage began."""
    if log_policy.xverbose or compact or log_policy.alert(text):
        getattr(ctx, "say", lambda _t: None)(text if log_policy.xverbose or not compact else compact)
    marks = getattr(ctx, "stage_marks", None)
    if isinstance(marks, list):
        marks.append((text, time.perf_counter()))


def _restate(ctx, text: str) -> None:
    """Other words for the stage that just ended, once it is known what it really did (Two stages plans its own step count)."""
    marks = getattr(ctx, "stage_marks", None)
    if isinstance(marks, list) and marks:
        marks[-1] = (text, marks[-1][1])


def timing_line(marks, end) -> str:
    """"encoding the prompt 0.8 s, sampling 26 steps ... 52.3 s (2.0 s per step), ..." from the stage marks: each stage lasts until the next one began."""
    parts = []
    for i, (text, began) in enumerate(marks):
        took = (marks[i + 1][1] if i + 1 < len(marks) else end) - began
        label = re.sub(r"\s*\([^()]*,[^()]*\)", "", text)                   # a list or the host's memory in brackets is for the log line only
        label = re.split(r" at |, |: ", label)[0]
        steps = re.match(r"sampling (\d+) steps", text)
        parts.append(f"{label}: {took:.1f} s" + (f" ({took / int(steps.group(1)):.2f} s per step)" if steps and int(steps.group(1)) else ""))
    return "; ".join(parts)


def card_devices(ctx, wanted="auto") -> list:
    """The devices one job spreads over: the card the backend runs on first, then every other CUDA card the process sees.
    `wanted` is "auto" (all of them), 1 (this card alone) or a number of cards."""
    if ctx.device.type != "cuda" or wanted == 1 or wanted is False:
        return [ctx.device]
    count = torch.cuda.device_count()
    first = ctx.device.index if ctx.device.index is not None else torch.cuda.current_device()
    others = [torch.device("cuda", i) for i in range(count) if i != first]
    every = [torch.device("cuda", first), *others]
    return every if wanted in ("auto", None, True) else every[:max(1, int(wanted))]


# Attention hooks whose code was read for several cards: each card calls them with its own share of the heads (info["head_offset"]) over the
# whole sequence, so a hook may not assume all heads, and a tensor it keeps must be kept per device. Any other attention hook keeps the step on one card.
CARD_SAFE_ATTENTION = (".attention_steering.", ".ideas.", ".sla.", ".prompt_markup.", ".block_map.", ".attention_bandit.", ".attention_temperature.")


def cards_unsafe_attention(hooks) -> str:
    """"" when every attention hook of the run is known to work on several cards, else a sentence naming the first that is not."""
    for fn in getattr(hooks, "points", {}).get("attention", ()):
        where = getattr(fn, "__module__", "") + "."
        if not any(name in where for name in CARD_SAFE_ATTENTION):
            return f"the attention hook of {getattr(fn, '__module__', '?').replace('engine.modules.', '')} has not been made to work on several cards"
    return ""


# Keep the parallel runner available for development, but pin both H3 and
# the decoder to the selected device until multi-GPU support is revalidated.
MULTI_GPU = False


def _attach_cards(model, ctx, manifest) -> None:
    """Sets the denoiser up to run its blocks on every card there is (`model.cards` in the manifest: "auto", 1, or a count)."""
    from .cards import Cards
    wanted = (manifest.get("model") or {}).get("cards", "auto")
    devices = card_devices(ctx, wanted if MULTI_GPU else 1)
    denoiser = getattr(model, "denoiser", None)
    if denoiser is None:
        return
    spread = getattr(getattr(model, "video_vae", None), "spread", None)
    if spread is not None:
        text = spread(devices)                                  # the video decoder's tiles use every card too
        if text:
            ctx.note("Cards", text)
    if len(devices) < 2:
        denoiser.cards = None
        return
    if denoiser.cards is None or denoiser.cards.devices != devices:
        denoiser.cards = Cards(devices)
        ctx.note("Cards", f"one job on {len(devices)} cards: " + ", ".join(torch.cuda.get_device_name(d) for d in devices))
    denoiser.cards.sink = lambda text: ctx.note("Cards", text)
    denoiser.cards.flush()


def _report_cards(model, ctx) -> None:
    cards = getattr(getattr(model, "denoiser", None), "cards", None)
    if cards is None:
        return
    cards.flush()
    if cards.steps:
        peak = ", ".join(f"{d} {p / 2**30:.1f} GB" for d, p in zip(cards.active, cards.peak))
        ctx.note("Cards", f"{cards.steps} step(s) on {len(cards.active)} cards, {cards.seconds / cards.steps:.2f} s a step in the blocks"
                          + (f", most held in a step: {peak}" if peak and any(cards.peak) else ""))
    cards.steps, cards.seconds = 0, 0.0


@contextlib.contextmanager
def changing_weights(ctx, key):
    """Layers are changed in place inside. A failure may leave some of them half made, so the model is loaded again on the next attempt."""
    try:
        yield
    except Exception:
        ctx.cache.discard(key)
        raise


def _place_lora_weights(ctx, key, name, state):
    hooks = ctx.hooks
    with changing_weights(ctx, key):
        part = getattr(ctx.memory, "parts", {}).get(name)
        if part is not None and part.on_device and not part.users:
            # A run that was stopped or failed leaves the part on the card. Its home copies are taken again below, and would be the card's.
            ctx.memory.release(name)
        if not hooks.merges:
            if state.get("layers") and name in ctx.memory.parts and not ctx.memory.parts[name].users:
                ctx.memory.release(name)             # a part still carrying the last job's merged weights is sent home, so the restored ones are what it keeps
            hooks.merge_restore(state)
            return
        part = ctx.memory.parts[name]
        kept = state.get("key") == tuple(hooks.merge_key) and bool(state.get("layers"))
        if not kept and not part.users:
            ctx.memory.release(name)
        began = time.perf_counter()
        folded = hooks.merge_in(ctx.device, True, state, part)
    if folded < 0:
        _say(ctx, f"LoRA merge from the last run kept ({-folded} layers)")
    elif folded:
        _say(ctx, f"LoRA merged into {folded} layers in {time.perf_counter() - began:.1f} s{_host('host memory')}")


def _speed_notes(ctx, title: str, weights: str, drafted: int) -> None:
    """After sampling: what of the speed-ups asked for did not run."""
    from backend.quant import draft_report, ran_report, turned_off_report
    said = [ran_report(), draft_report(drafted) if weights.endswith("fp4") else "", turned_off_report()]
    for line in filter(None, said):
        ctx.note(title, line)
        if not log_policy.alert(line):                                    # the backend's own log too (a problem is put there by the note itself)
            logging.getLogger(__name__).info("%s: %s", title, line)


def run(manifest, ctx) -> dict:
    return timed(_run, manifest, ctx)


def timed(work, manifest, ctx) -> dict:
    """The stages of one job, timed: the seconds each took go on the job as a note (so a slow run shows where the time went)."""
    marks = []
    try:
        ctx.stage_marks = marks
    except AttributeError:                                           # a context that takes no attributes (tests): nothing is timed
        marks = None
    result = work(manifest, ctx)
    if marks:
        note = getattr(ctx, "note", None)
        if callable(note):
            note("Timing", timing_line(marks, time.perf_counter()))
    return result


def _run(manifest, ctx) -> dict:
    """The floor: prompt plus an empty video+audio latent, sampled, decoded, saved."""
    from backend.sampling import schedules, steppers
    size = manifest["size"]
    width, height = size["width"], size["height"]
    free = bool(((manifest.get("settings") or {}).get("full_control") or {}).get("enabled"))      # Full control: the refusals below step aside
    if free:
        if width % 16 or height % 16 or width < 16 or height < 16:
            raise ValueError(f"Even with full control a size is a multiple of 16 (the picture is 16 times its latent); {width}x{height} is not.")
    elif width % 32 or height % 32 or not (64 <= width <= MAX_SIDE and 64 <= height <= MAX_SIDE):
        raise ValueError(f"MiniMax H3 sizes are multiples of 32 from 64 to {MAX_SIDE}; {width}x{height} is not.")
    length = size["length"]
    if not free and not 5 <= length <= 3600:
        raise ValueError("The length must be between 5 and 3600 frames.")
    if not free and size.get("fps", FPS) != FPS:
        raise ValueError(f"MiniMax H3 makes {FPS} frames a second; the request asks for {size.get('fps')}.")
    frames_out = frame_count(length)
    need = frames_out * width * height * 3 * 4                # the decoded clip, in float
    total = _host_memory()
    if total and need > total // 3:                           # said, not refused: the machine may have swap, or room the count does not see
        logging.getLogger(__name__).info("a %dx%d clip of %d frames needs about %.0f GB of memory to decode and save (this machine has %.0f GB)",
                                         width, height, frames_out, need / 2**30, total / 2**30)
    precision = manifest["model"].get("text_precision", "fp32")
    if precision not in TEXT_PRECISIONS:
        raise ValueError(f"The text encoder runs in {', '.join(TEXT_PRECISIONS)}; {precision!r} is not one of them.")
    ffmpeg_path()
    settings = sampling_settings(manifest, free)
    files = manifest["model"]["files"]
    weights = manifest["model"].get("weights", "stored")
    if weights not in WEIGHTS:
        raise ValueError(f"MiniMax H3 weights are {' or '.join(WEIGHTS)}; {weights!r} is not one of them.")
    for line in slow_weights(weights, ctx.device):
        ctx.note("MiniMax H3", line)
    shas = {part: files[part]["sha256"] for part in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    key = ("h3", tuple(sorted(shas.items())), str(ctx.dtype), weights)
    hit = ctx.cache.get(key)
    if hit is None:
        _say(ctx, f"loading MiniMax H3 ({weights} weights) to {ctx.device}", compact=f"Loading MiniMax H3 ({weights} weights)")
        dtype = torch.float32 if ctx.device.type == "cpu" else ctx.dtype
        model = H3({p: ctx.model_file(s) for p, s in shas.items()}, dtype=dtype, weights=weights, device=ctx.device, check=ctx.check_cancel)
        if model.weights_note:
            ctx.note("MiniMax H3", model.weights_note)
        names = ctx.cache.add(key, model, model.parts(), stream={"h3.dit": "blocks", "h3.text": "model.layers"})
        _say(ctx, "model loaded", compact="Model loaded")
    else:
        model, names = hit
        _say(ctx, "the model is already loaded", compact=f"Using loaded model ({weights} weights)")
    hooks = ctx.hooks
    _attach_cards(model, ctx, manifest)
    ctx.join("load", model=model)

    ctx.check_cancel()
    pictures_in = _pictures(manifest, ctx, width, height)
    prepared = {"prompt": manifest["inputs"]["prompt"], "seconds": frames_out / FPS, "frames": frames_out, "fps": FPS, "width": width, "height": height,
                "media": (manifest.get("inputs") or {}).get("media") or {}}                 # the prompt enhancer may rewrite it here
    _say(ctx, "preparing the prompt and pictures (the prompt enhancer works here)", compact="Preparing the prompt")
    ctx.join("prepare", model=model, values=prepared)
    asked = (manifest.get("settings") or {}).get("text_reading") or {}
    model.reading = str(asked.get("reading") or "once") if asked.get("enabled") else "once"          # the model stays loaded between runs: set by every one of them
    markup, spoken = None, prepared["prompt"]
    if prepared.get("markup"):                                        # Prompt markup: (word:1.5) and [a|b] come out before the encoder reads the text
        from shared import markup as mk
        alt = prepared.get("alternatives") or {}
        markup = mk.parse(prepared["prompt"], main=alt.get("main", "while"))
        spoken = markup["clean"]
    images_in = [p["image"] for p in pictures_in]
    if any(str(role).startswith("reference_") and files_in for role, files_in in prepared["media"].items()):
        _say(ctx, "reading the reference files", compact="Reading reference files")
    ref_plan = _reference_plan(manifest, ctx, width, height, frames_out)
    ref_items, shown = _numbered(ref_plan["items"], images_in, ref_plan.get("carried", False))
    if ref_items and images_in and "<picture" in spoken.lower():
        told = " and ".join(f"the {'first' if p['index'] == 0 else 'last'} frame is <Picture {shown + n}>" for n, p in enumerate(pictures_in, 1))
        ctx.note("Pictures", f"<Picture 1> in the prompt is the first reference picture; {told}" if shown else f"in the prompt, {told}")
    # Pictures, clips and sounds first: everything the text model does for this run then follows in one go, and nothing pushes it off the card in between.
    if pictures_in or ref_plan["blocks"]:
        _say(ctx, "encoding the pictures and references", compact="Encoding references")
    keyframes = []
    if pictures_in:
        with ctx.memory.use(names["h3.vae"]):
            for p in pictures_in:
                keyframes.append({"index": p["index"] if p["index"] >= 0 else frames_out - 1, "latent": model.encode_picture(p["image"], ctx.device)})

    refs = []
    ref_began = time.perf_counter()
    pruning = prepared.get("ref_prune")
    if pruning:
        pruning["start"](ref_plan["blocks"])                       # Codec pruning: the masks are made on the CPU while the card encodes the same references
    if ref_plan["blocks"]:
        from . import references
        has_video = any(b["kind"] in ("image", "video") for b in ref_plan["blocks"])
        has_sound = any(b.get("sound") is not None for b in ref_plan["blocks"])
        with contextlib.ExitStack() as held_vaes:
            if has_video:
                held_vaes.enter_context(ctx.memory.use(names["h3.vae"]))
            if has_sound:
                held_vaes.enter_context(ctx.memory.use(names["h3.audio"]))
            refs = references.encode_blocks(ref_plan["blocks"], (lambda f: model.encode_video_frames(f, ctx.device)) if has_video else None,
                                            (lambda w: model.encode_sound(w, ctx.device)) if has_sound else None)
        _say(ctx, f"{len(refs)} reference(s) encoded in {time.perf_counter() - ref_began:.1f} s")
        if pruning:
            ctx.note("Codec pruning", _pruned_note(refs))
    ctx.check_cancel()
    _say(ctx, "encoding the prompt" + (f" with {len(pictures_in)} picture(s)" if pictures_in else ""), compact="Encoding prompt")
    report = getattr(ctx.memory, "report", None)
    began, moving = time.perf_counter(), getattr(report, "load_seconds", 0.0)
    with ctx.memory.use(names["h3.text"], working_bytes=TEXT_WORKING):
        moved = getattr(report, "load_seconds", 0.0) - moving                # the weights' trip to the card, apart from the reading itself
        asked = time.perf_counter()
        capture = contextlib.nullcontext()
        steering = (manifest.get("settings") or {}).get("attention_steering") or {}
        if (steering.get("enabled") and steering.get("interpret") and not steering.get("force")
                and ((manifest.get("learned") or {}).get("attention_steering") or {}).get("interpretation")):
            from engine.modules.attention_steering.interpret_h3 import collect
            capture = collect(model, spoken, steering.get("wide_interpret"))
        with capture as depths:
            cond = model.encode(spoken, precision, images=images_in, **({"ref_items": ref_items} if ref_items else {}))
    _say(ctx, f"prompt encoded in {time.perf_counter() - began:.1f} s: {moved:.1f} s to bring the text model to the card, "
              f"{time.perf_counter() - asked:.1f} s reading {int(getattr(getattr(cond, 'embeds', None), 'shape', (0, 0))[1])} tokens{_host('host memory')}", compact=f"Prompt encoded in {time.perf_counter() - began:.1f} s, {moved:.1f} s of it moving the text model")
    if markup is not None:
        from . import placing
        found = placing.spans_of(model.tokenizer, spoken, markup["weighted"], cond.embeds.shape[1]) if (markup["weighted"] or markup["variants"]) else None
        if (markup["weighted"] or markup["variants"]) and found is None:
            ctx.note("Prompt markup", "NOT applied: the prompt's words could not be placed in the encoded text. The prompt still went in, without the markup.")
        prepared["placed"] = found if markup["weighted"] else None
        if markup["extra"]:
            ctx.note("Prompt markup", f"[a|b] takes 2 options; the {markup['extra']} after them are ignored")
        held_options = {}

        def options():
            """One whole conditioning per [a|b] option (the prompt's rows swapped), or None."""
            if not (markup["variants"] and (prepared.get("alternatives") or {}).get("separate") and found is not None):
                return None
            if "got" not in held_options:
                with ctx.memory.use(names["h3.text"], working_bytes=TEXT_WORKING):
                    held_options["got"] = placing.option_embeds(lambda t: model.encode(t, precision, images=images_in, **({"ref_items": ref_items} if ref_items else {})), model.tokenizer,
                                                                cond.embeds, found["base"], markup["variants"])
                if held_options["got"] is None:
                    ctx.note("Prompt markup", "a [a|b] option's prompt could not be placed; the options are off")
            return held_options["got"]
        prepared["options"] = options
    ctx.check_cancel()
    frames, shapes = latent_shapes(width, height, length)
    steps = settings["steps"]
    own_flow = None
    if settings["shift"] or settings["audio_shift"]:                # the person chose the flow shifts: the schedule and the model calls use them
        own_flow = S.ModelSamplingAV(shift=settings["shift"] or model.sampling.shift, audio_shift=settings["audio_shift"] or model.sampling.audio_shift)
        _say(ctx, f"flow shift {own_flow.shift:g} (video), {own_flow.audio_shift:g} (audio)")
    base_sigmas = schedules.SCHEDULES[settings["schedule"]](own_flow or model.sampling, steps)
    hooks.state.steps = len(base_sigmas) - 1
    negative_text = str((manifest.get("inputs") or {}).get("negative") or "").strip()
    held = {}

    def negative():
        """(embeds, token tags) of the negative prompt, or None without one. It is read when a module asks, so a run that needs none
        never loads the text encoder a second time."""
        if not negative_text:
            return None
        if "got" not in held:
            with ctx.memory.use(names["h3.text"], working_bytes=TEXT_WORKING):
                neg = model.encode(negative_text, precision)
            held["got"] = (neg.embeds, neg.token_tags)
        return held["got"]

    prompt_rows = cond.embeds.shape[1] if getattr(cond, "embeds", None) is not None else 0      # a module may add rows after the prompt's own

    def prompt_offsets():
        from .placing import place
        if not hasattr(model, "tokenizer") or not spoken:
            return None
        return place(model.tokenizer, spoken, prompt_rows, verify=True)

    def reader(work):
        """work(text encoder, tokenizer) with the text encoder on the card."""
        with ctx.memory.use(names["h3.text"], working_bytes=TEXT_WORKING), torch.no_grad():
            return work(model.text_encoder, model.tokenizer)

    def encode(text):
        """Another text read the way the prompt was: behind the same pictures and references."""
        return _encode_timed(ctx, model, names, text, precision, images_in, ref_items)

    sample_values = {"encoder_depths": depths, "encode": encode, "sampling_manifest": manifest, "camera_key": prepared.get("camera_key", 0), "prompt_offsets": prompt_offsets, "reader": reader if hasattr(model, "tokenizer") else None,
                     "spoken": spoken, "streaming": None, "stages": None, "noise_edit": None, "seed_search": None, "stepper_wrap": None, "sampling": own_flow, "negative": negative, "options": prepared.get("options"), "placed": prepared.get("placed"),
                     "text_tags": getattr(cond, "token_tags", None), "prompt": getattr(cond, "embeds", None),
                     "plain_prompt": getattr(cond, "plain", None)}       # the prompt as one reading gives it: ratings of the same prompt belong together however it is read. Two stages may hand its plan here; the prompt is read-only
    _say(ctx, "setting up the run's modules (attention, adapters, schedule)", compact="Setting up modules")
    ctx.join("sample", model=model, values=sample_values)
    # Streaming may have registered after Ideas. Resolve the opening
    # prompt only once every sampling module has supplied its settings.
    prepare_ideas = sample_values.pop("prepare_ideas", None)
    if prepare_ideas:
        cfg = sample_values.get("streaming") or {}
        timed = cfg.get("timed")
        if timed:
            from . import stream
            frames = stream.chunk_frames(max(2, min(128, int(cfg.get("chunk", stream.CHUNK_LATENTS)))))
            sample_values["timed_opening"] = stream.chunk_prompt(timed, 0, frames, FPS) >= 0
        prepare_ideas()
    if "steered_prompt" in sample_values:
        cond = cond._replace(embeds=sample_values["steered_prompt"], token_tags=sample_values.get("steered_tags", cond.token_tags))
    sigmas = hooks.schedule(base_sigmas)                              # the modules that bend the schedule have registered by now
    # Do not regenerate a grid owned or bent by an adapter or a schedule hook.
    if sigmas is base_sigmas:
        sample_values["base_schedule"] = settings["schedule"]
    hooks.state.steps = len(sigmas) - 1

    if getattr(hooks.state, "dwd", False) and getattr(sample_values["stages"], "steppe", None) is not None:
        ctx.note("Two stages", "Not used this time: the pi-H3 DWD adapter paints the finished picture itself, so there is nothing for the Steppe upscaler "
                               "to enlarge. The run is drawn at the full size.")
        sample_values["stages"] = None

    streaming = sample_values.get("streaming")
    if streaming is None and frames_out != length:
        ctx.note("Length", f"H3 makes {frames_out} frames where {length} were asked: its clips are 5, 22, 39 ... frames long (steps of 17)")
    chunks, shown = [0, 1], [0]                              # a streamed run sets which chunk of how many this is

    def before(i, sigma, x):
        ctx.check_cancel()
        if streaming is not None and getattr(getattr(ctx, "control", None), "soft", None) is not None and ctx.control.soft.is_set():
            from backend.jobs import Cancelled
            raise Cancelled()                      # a soft Stop: the chunk in progress is dropped, the finished ones are the result

    def after(i, x, denoised):
        if not torch.isfinite(denoised).all():
            raise FloatingPointError(f"The denoiser returned NaN or infinity at step {i + 1}" + (f" of chunk {chunks[0] + 1}." if chunks[1] > 1 else "."))
        own = hooks.state.steps or steps                                    # the steps that really run: Two stages counts its own
        total = own * chunks[1]
        done_now = min(total, max(shown[0], own * chunks[0] + i + 1))             # the bar only moves forward (a stage plan restarts its own step count)
        shown[0] = done_now
        ctx.progress(done_now, total)

    refs_first = None
    stages_in = sample_values.get("stages")
    media = prepared["media"]
    motion = None
    if media.get("motion_context"):
        if ((streaming is not None and not streaming.get("motion_continuity"))
                or getattr(stages_in, "c2s", False) or getattr(stages_in, "steppe", None) is not None
                or sample_values["seed_search"] is not None or getattr(hooks.state, "dwd", False)
                or any(k["index"] == 0 for k in keyframes)):
            ctx.note("Motion continuity", "Skipped for this run because the current sampling mode or start frame uses a different opening.")
        else:
            _, extended = latent_shapes(width, height, length + motion_context.FRAMES)
            # Only whole steps of real sound are held. A 29th step would be mostly silence, heard at the start of the clip.
            motion = motion_context.load(ctx, model, names, media, width, height, motion_context.AUDIO_STEPS)
            if motion is not None:
                if streaming is None:
                    shapes = extended
                    keyframes = [{**k, "index": k["index"] + motion_context.FRAMES} for k in keyframes]
                ctx.note("Motion continuity", "Carrying motion" + (" and sound" if motion[1] is not None else "") + " from the previous scene.")
    if refs and stages_in is not None and getattr(stages_in, "shrink_refs", False) and any(b["kind"] == "image" for b in ref_plan["blocks"]) \
            and not any(b["kind"] == "video" for b in ref_plan["blocks"]):          # a clip among the references stays full size, so the pictures stay beside it
        ratio = stages_in.small_ratio(shapes[0][-2], shapes[0][-1])
        if ratio < 1.0:
            from . import references
            small_blocks = references.shrink_blocks(ref_plan["blocks"], ratio)
            if prepared.get("ref_prune"):
                prepared["ref_prune"]["start"](small_blocks)              # the small pictures are pruned at their own size
            with ctx.memory.use(names["h3.vae"]):
                small = references.encode_blocks(small_blocks, lambda f: model.encode_video_frames(f, ctx.device), None)
            it = iter(small)
            refs_first = [next(it) if r["kind"] == "image" else r for r in refs]
            tokens = lambda rs: sum(int(r["latent_h"]) * int(r["latent_w"]) for r in rs if r["kind"] == "image")
            ctx.note("MiniMax H3", f"reference pictures at the first stage's size: {len(small)} picture(s), {tokens(refs_first)} picture positions a frame "
                                   f"instead of {tokens(refs)} at the full size")
    _say(ctx, "placing the weights" + _host("host memory"), compact="Placing the model")
    state = model.__dict__.setdefault("merge_state", {})              # what an earlier run left folded into the weights (kept on the model)
    settle = unpack = False
    if hasattr(model, "denoiser") and names["h3.dit"] in ctx.memory.parts:
        dit = ctx.memory.parts[names["h3.dit"]]
        unpack = room_unpacked(ctx.memory, names["h3.dit"], model.denoiser, denoise_working(shapes))
        settle = dit.settled or ctx.memory.can_settle(names["h3.dit"], finished_bytes(model.denoiser), SETTLE_HEADROOM, denoise_working(shapes))
        if settle:                                                    # each block is made on the card and stays there: no copy in host memory
            from backend.quant import Int8RotLinear, LazyInt8Linear
            for layer in model.denoiser.modules():
                if isinstance(layer, (LazyInt8Linear, Int8RotLinear)):
                    layer.store_on = ctx.device
    _place_lora_weights(ctx, key, names["h3.dit"], state)
    began = time.perf_counter()
    with changing_weights(ctx, key):
        lazy = finish_lazy(model.denoiser, ctx.device, ctx.memory.parts.get(names["h3.dit"]), unpack) if hasattr(model, "denoiser") else 0
    if hasattr(model, "denoiser") and packed_note(model.denoiser):
        ctx.note("MiniMax H3", packed_note(model.denoiser))
    if lazy:
        _say(ctx, f"{lazy} layers made int8 from the file's weights in {time.perf_counter() - began:.1f} s{_host('host memory')}")
    if hasattr(model, "denoiser") and weights in ("fp8_rot_fp4", "int8_fp4"):
        from backend.quant import Int8RotLinear
        drafts = sum(1 for m in model.denoiser.modules() if isinstance(m, Int8RotLinear) and m.draft is not None)
        total = sum(1 for m in model.denoiser.modules() if isinstance(m, Int8RotLinear))
        ctx.note("MiniMax H3", f"fp4 first stage: {drafts} of {total} int8 layers hold their fp4 copy"
                 + ("" if drafts and getattr(model.denoiser, "fp4_draft", False) else "; the first stage runs on the plain int8 path"))
    if settle:
        with changing_weights(ctx, key):
            ctx.memory.settle(names["h3.dit"])
        _say(ctx, f"the denoiser lives on the card ({ctx.memory.parts[names['h3.dit']].bytes / 2**30:.0f} GiB), with no copy in host memory{_host('host memory')}")
    if streaming is not None and stages_in is not None and getattr(stages_in, "steppe", None) is not None:
        raise ValueError("Two stages with the Steppe upscaler does not work with Streaming. Turn one off.")
    from backend.quant import DRAFT_CALLS, ran_reset
    drafted = DRAFT_CALLS[0]
    ran_reset()
    if streaming is not None:
        from . import stream
        made_in_chunks = stream.run(stream.Env(
            ctx=ctx, model=model, names=names, cond=cond, shapes=shapes, sigmas=sigmas, stepper=steppers.STEPPERS[settings["sampler"]], hooks=hooks,
            before=before, after=after, chunks=chunks, keyframes=keyframes, refs=refs, refs_first=refs_first,
            sample_values=sample_values, seed=manifest["seed"], length=length, fps=FPS, config=streaming, prompt=spoken,
            encode=encode, motion=motion, keep_clean=bool(manifest.get("keep_clean"))))
        _speed_notes(ctx, "MiniMax H3", weights, drafted)
        return made_in_chunks
    _say(ctx, ("sampling in stages" if stages_in is not None else f"sampling {hooks.state.steps} steps") + f" at {width}x{height}, {length} frames", compact="Sampling")
    cards = getattr(getattr(model, "denoiser", None), "cards", None)
    if cards is not None:
        cards.plan_for(denoise_working(shapes))                         # how much room each card keeps for its share of the step
        cards.hold_back = cards_unsafe_attention(hooks)
    with ctx.memory.use(names["h3.dit"], working_bytes=denoise_working(shapes)):
        video, audio = model.denoise(cond, shapes, manifest["seed"], sigmas, steppers.STEPPERS[settings["sampler"]],
                                     hooks.stepper(before, after), ctx.device, wrap=hooks.wrap, state=hooks.state,
                                     run_hooks=hooks, stages=sample_values["stages"],
                                     note=lambda text: ctx.note("Two stages", text), keyframes=keyframes,
                                     noise_edit=sample_values["noise_edit"], seed_search=sample_values["seed_search"],
                                     stepper_wrap=sample_values["stepper_wrap"], sampling=sample_values["sampling"],
                                     cancel=ctx.check_cancel, **({"motion": motion} if motion is not None else {}),
                                     **({"refs": refs} if refs else {}), **({"refs_first": refs_first} if refs_first else {}))
    _restate(ctx, f"sampling {hooks.state.steps} steps at {width}x{height}")
    _speed_notes(ctx, "MiniMax H3", weights, drafted)
    ctx.check_cancel()
    ctx.memory.release(names["h3.dit"])
    steppe_frames = False
    if stages_in is not None and getattr(stages_in, "steppe", None) is not None:        # the clip was drawn small: a Steppe network makes it big (and fast), then the VAE decodes it
        _say(ctx, "enlarging the clip with the Steppe network" + _host("host memory"), compact="Upscaling")
        began = time.perf_counter()
        small_size = tuple(video.shape[-2:])
        video, steppe_frames = stages_in.steppe_finish(video, shapes[0][-2], shapes[0][-1], seed=manifest["seed"])
        ctx.note("Two stages", f"Steppe made latent {small_size[0]}x{small_size[1]} into {video.shape[-2]}x{video.shape[-1]} with "
                               f"{video.shape[2]} latent frames in {time.perf_counter() - began:.1f} s")
        ctx.check_cancel()
    station = {"video_decoder": None, "video_decoder_part": None}      # a module may pick another decoder here
    ctx.join("decode", model=model, values=station)
    decoder_part = station["video_decoder_part"] or names["h3.vae"]
    made = hooks.state.pixels
    if hooks.state.dwd and made is None:
        raise ValueError("The picture comes from the pi-H3 DWD adapter's last step, which was never reached.")
    _report_cards(model, ctx)
    from backend import attention as attention_providers
    asked = getattr(hooks.state, "attention", "sdpa")
    why = attention_providers.WHY.get(asked)
    if why:
        ctx.note("Attention", f"{asked} attention did not run on this card ({why}); PyTorch's attention ran instead")
    _say(ctx, ("decoding sound" if made is not None else "decoding picture and sound") + _host("host memory"), compact="Decoding video and audio")
    with (contextlib.nullcontext() if made is not None else ctx.memory.use(decoder_part)), ctx.memory.use(names["h3.audio"]):
        pictures, sound = model.decode(video, audio, decoder=station["video_decoder"], pixels=made)
    if not (torch.isfinite(pictures).all() and torch.isfinite(sound).all()):
        raise FloatingPointError("The decoders returned NaN or infinity.")
    if motion is not None:
        overlap = motion_context.FRAMES
        pictures = pictures[overlap:overlap + frames]
        sound = sound[..., round(overlap / FPS * model.audio_vae.sample_rate):round((overlap + frames) / FPS * model.audio_vae.sample_rate)]
    elif not steppe_frames:
        pictures = pictures[:frames]                                  # a doubled frame rate has about twice the frames: all of them stay
    station = {"pictures": pictures, "fps": FPS * 2 if steppe_frames else FPS, "sound": sound, "sample_rate": model.audio_vae.sample_rate, "encode": None}       # a module may add or cut frames here (and raise the rate), or finish the look
    if manifest.get("keep_clean"):
        station["keep_clean"] = lambda frames: _keep_clean(ctx, station, frames)
    ctx.join("post", model=model, values=station)
    pictures, fps, sound = station["pictures"], station["fps"], station["sound"]
    ctx.join("save", model=model)
    _say(ctx, f"saving {pictures.shape[0]} frames at {fps} fps", compact="Saving video")
    wav = wav_bytes(sound, model.audio_vae.sample_rate)
    audio_sha = ctx.save(wav, "audio/wav")                        # kept even if the video cannot be written
    options = {"encode": station.get("encode") or {"encoder": "auto"}, "note": lambda t: ctx.note("Save", t)}      # no save module: the setting's own default
    video = getattr(ctx, "when_room", lambda make: make())(lambda: mp4_bytes(pictures, wav, fps, ctx.job_id, **options))
    return {"video": [ctx.save(video, "video/mp4")], **({"clean": [station["clean"]]} if station.get("clean") else {})}                 # the sound is inside the video; the separate file stays in the store only


def _encode_timed(ctx, model, names, text, precision, images, ref_items):
    with ctx.memory.use(names["h3.text"], working_bytes=TEXT_WORKING):
        return model.encode(text, precision, images=images, **({"ref_items": ref_items} if ref_items else {}))


def _pictures(manifest, ctx, width: int, height: int) -> list:
    """The start picture (and a last one) the job carries, each stretched to the canvas, so both pinned frames are framed alike:
    [{"index", "image": [1, H, W, 3]}]."""
    from backend import pictures
    media = (manifest.get("inputs") or {}).get("media") or {}
    out = []
    for role, index in (("source_image", 0), ("last_image", -1)):
        for item in (media.get(role) or [])[:1]:
            path = ctx.assets.path(item["sha256"])
            w, h = pictures.size(path)
            if abs(w * height / (h * width) - 1) > 0.05:
                ctx.note("Pictures", f"the {'first frame' if index == 0 else 'last frame'} is {w}x{h} and the clip {width}x{height}: it was stretched to "
                                     "fit. Crop it to the clip's shape to avoid that.")
            out.append({"index": index, "image": pictures.load(path, width, height, stretch=True)})
    return out


def _numbered(items: list, frames: list, carried: bool = False):
    """(what the text model reads, in the order the prompt counts it; how many pictures stand before the frames): the scene's reference pictures, then
    its first and last frame, then clips and sounds. <Picture 1> is so the first reference with and without a first frame. The last frame of the
    scene before (`carried`, the last picture of `items`) is nothing the person picked, so it never takes the number of something they did pick:
    it goes after the scene's references, and after the frames of a scene that has none. (None, 0) without references: the frames go in on their own."""
    if not items:
        return None, 0
    pictures = [i for i in items if i["type"] == "image"]
    at = 0 if carried and len(pictures) == 1 else len(pictures)
    return [*pictures[:at], *({"type": "image", "data": im} for im in frames), *pictures[at:], *(i for i in items if i["type"] != "image")], at


def _probe_line(p) -> str:
    """Where the first model call at one size spent its time: the layout, the embedding, and the blocks (the first, the slowest and the typical one)."""
    blocks = p.get("blocks") or []
    if not blocks:
        return f"first call at {p['rows']} rows: layout {p['layout']:.2f} s, embedding {p['embed']:.2f} s"
    typical = sorted(blocks[1:] or blocks)[len(blocks[1:] or blocks) // 2]
    slow = max(range(len(blocks)), key=lambda i: blocks[i])
    return (f"first call at {p['rows']} rows: layout {p['layout']:.2f} s, embedding {p['embed']:.2f} s, blocks {sum(blocks):.2f} s in all "
            f"(block 0 {blocks[0]:.2f} s, typical block {typical:.3f} s, slowest block {slow} {blocks[slow]:.2f} s)")


def _pruned_note(refs) -> str:
    """What Codec pruning left of the references: kept of all tokens, per reference."""
    parts, kept, total = [], 0, 0
    for i, r in enumerate(refs, 1):
        if r["kind"] not in ("image", "video", "video_audio"):
            continue
        n = int(r["latent"].shape[2]) * (int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2)
        k = int(r["keep"].sum()) if r.get("keep") is not None else n
        kept, total = kept + k, total + n
        parts.append(f"{'picture' if r['kind'] == 'image' else 'clip'} {i}: {k} of {n}")
    if not total:
        return "there is no reference picture or clip to prune"
    return (f"kept {kept} of {total} reference tokens ({100 * kept / total:.0f}%): " + ", ".join(parts)
            + ". The text encoder still reads every reference token; the paper's LoRA was trained with some of them left out there too.")


def _reference_plan(manifest, ctx, width: int, height: int, frames_out: int) -> dict:
    """The job's reference_1, reference_2, ... files (pictures, clips, sound) ready to encode: {"items", "blocks"}."""
    from . import references
    media = (manifest.get("inputs") or {}).get("media") or {}
    found, carried = [], False                    # the last frame of the scene before is the last of the pictures, whatever its number
    for role in media:
        tail = str(role).rsplit("_", 1)[-1]
        if str(role).startswith("reference_") and tail.isdigit():
            for item in (media[role] or [])[:1]:
                path = ctx.assets.path(item["sha256"])
                carried = carried or item.get("carried") is True
                found.append((int(tail) + (1000 if item.get("carried") is True else 0), {"path": path, "name": item.get("name") if references.kind_of(item.get("name") or "", None) else None}))
    if not found:
        return {"items": [], "blocks": [], "carried": False}
    mode = ((manifest.get("model") or {}).get("reference_size")) or "match"
    if mode not in ("match", "max"):
        raise ValueError("The reference picture size is 'match' or 'max'.")
    return {**references.plan([it for _, it in sorted(found, key=lambda t: t[0])], frames_out, width, height, mode), "carried": carried}


def _host_memory() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0                                                   # Windows: no check here


def ffmpeg_path() -> str:
    import shutil
    path = shutil.which("ffmpeg")
    if not path:
        raise ValueError("Saving a video needs ffmpeg, which this server does not have. Install ffmpeg and try again.")
    return path


def wav_bytes(sound: torch.Tensor, rate: int) -> bytes:
    pcm = (sound.T.contiguous().cpu().numpy() * 32767.0).round().astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


ENCODERS = ("auto", "gpu", "cpu")
CODECS = ("h264", "h265", "av1")
NAMES = {"h264": "H.264", "h265": "H.265", "av1": "AV1"}
QUALITIES = ("standard", "high", "maximum")
# constant-quality numbers: the GPU encoder needs a lower number than x264/x265 for the same look; 23 smears fine texture on a diffusion picture
AV1_QUALITY = {"gpu": {"standard": "36", "high": "28", "maximum": "20"}, "cpu": {"standard": "38", "high": "30", "maximum": "22"}}
QUALITY = {"gpu": {"standard": "23", "high": "16", "maximum": "10"}, "cpu": {"standard": "23", "high": "16", "maximum": "9"}}


def video_codec_args(codec: str, gpu: bool, quality: str) -> list:
    """ffmpeg's video encoder arguments for a codec on the GPU (NVENC) or the CPU, at a quality."""
    return [*_encoder_args(codec, gpu, quality), *KEYFRAMES]


def _encoder_args(codec: str, gpu: bool, quality: str) -> list:
    if codec == "av1":                    # about half an H.264 file at the same look: a result reaches a far computer sooner
        level = AV1_QUALITY["gpu" if gpu else "cpu"].get(quality, AV1_QUALITY["gpu" if gpu else "cpu"]["high"])
        if gpu:
            return ["-c:v", "av1_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", level, "-b:v", "0", "-pix_fmt", "yuv420p", *COLOURS]
        return ["-c:v", "libsvtav1", "-preset", "8", "-crf", level, "-pix_fmt", "yuv420p", *COLOURS, "-svtav1-params", "tune=0"]
    number = QUALITY["gpu" if gpu else "cpu"].get(quality, QUALITY["gpu" if gpu else "cpu"]["high"])
    if gpu:
        return ["-c:v", "hevc_nvenc" if codec == "h265" else "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", number, "-b:v", "0",
                "-pix_fmt", "yuv420p", *COLOURS] + (["-tag:v", "hvc1"] if codec == "h265" else [])
    return ["-c:v", "libx265" if codec == "h265" else "libx264", "-pix_fmt", "yuv420p", *COLOURS, "-crf", number] + (["-tag:v", "hvc1"] if codec == "h265" else [])


_GPU_ENCODER_REFUSED: set = set()        # the codecs the GPU encoder refused to start for in this process (a container without the encoder)


def _keep_clean(ctx, station, frames) -> None:
    """The clip as it stands before its look and watermark, kept beside the finished one for the scene that continues from it. A module
    of the post station calls this right before it changes the frames; an untouched clip needs no second file."""
    try:
        data = mp4_bytes(frames, wav_bytes(station["sound"], station["sample_rate"]), station["fps"], ctx.job_id, encode={"encoder": "auto"})
        station["clean"] = ctx.save(data, "video/mp4")
    except (OSError, ValueError) as exc:
        ctx.note("Save", f"the frames as generated could not be kept, so a scene that continues from this one starts from the finished video ({exc})")


def mp4_bytes(pictures: torch.Tensor, wav: bytes, fps: int, job: str, encode=None, note=None) -> bytes:
    """A video with AAC sound through the system's ffmpeg; the job id goes in the comment tag. `encode` ({"encoder", "codec", "quality"},
    default CPU H.264 at high quality): the GPU encoder when asked for and it works, else the CPU, and H.264 where this ffmpeg cannot write the chosen
    format (the video is kept either way, `note` says why).
    Frames go to ffmpeg a few at a time, so no second copy of the whole clip is made."""
    encode = {"encoder": "cpu", "codec": "h264", "quality": "high", **(encode or {})}
    if encode["encoder"] not in ENCODERS or encode["codec"] not in CODECS or encode["quality"] not in QUALITIES:
        raise ValueError("The save options are an encoder (auto, gpu, cpu), a codec (h264, h265, av1) and a quality (standard, high, maximum).")
    codec = encode["codec"]
    attempts = ([(codec, True)] if encode["encoder"] != "cpu" and codec not in _GPU_ENCODER_REFUSED else []) + [(codec, False)]      # a card that refused a codec once keeps refusing it: later videos in that codec go straight to the CPU
    if codec != "h264":
        attempts.append(("h264", False))
    why = None
    if encode["encoder"] != "cpu" and encode["codec"] in _GPU_ENCODER_REFUSED and note:
        note(f"saved on the CPU: the graphics card's encoder refused to start for {encode['codec'].upper()} earlier in this backend session")
    for form, gpu in attempts:
        try:
            data = _encode_mp4(pictures, wav, fps, job, video_codec_args(form, gpu, encode["quality"]))
        except ValueError as exc:
            if (form, gpu) == attempts[-1]:
                raise
            why = " | ".join(l.strip() for l in str(exc).split(": ", 1)[-1].splitlines() if l.strip())[-700:]            # all of ffmpeg's own lines, so the cause is readable
            if gpu and any(k in why.lower() for k in ("no capable devices", "cannot load", "openencodesession", "unsupported device", "cuda", "nvenc", "nvcuvid")):
                _GPU_ENCODER_REFUSED.add(encode["codec"])         # the card itself said no: later videos in this codec skip it
            continue
        if form != codec and note:
            note(f"the ffmpeg of this backend could not write {NAMES[codec]} ({why}); saved as H.264 instead")
        elif why and note:
            note(f"the GPU encoder could not write the video ({why}); saved on the CPU instead")
        elif note and gpu:
            note(f"saved by the graphics card's encoder ({NAMES[form]})")
        elif note and encode["encoder"] == "cpu":
            note(f"saved on the CPU ({NAMES[form]}): the Video encoder setting is CPU")
        return data
    raise ValueError("no encoder could write the video")


def encode_limit(frames: int, width: int, height: int) -> float:
    """Seconds an encoder may take before it counts as stuck: far more than the slowest one needs on a weak computer."""
    return 300 + frames * (1 + 10 * width * height / 1e6)


def _encode_mp4(pictures, wav, fps, job, video_args) -> bytes:
    ffmpeg = ffmpeg_path()
    n, h, w, _ = pictures.shape
    with tempfile.TemporaryDirectory(prefix="funui-mp4-") as tmp:
        sound = Path(tmp) / "sound.wav"
        sound.write_bytes(wav)
        target = Path(tmp) / "out.mp4"
        cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-i", str(sound), "-map", "0:v", "-map", "1:a",
               *video_args, "-c:a", "aac", "-b:a", "192k",
               "-metadata", f"comment=funui_job={job}", "-movflags", "+faststart", str(target)]
        errors = Path(tmp) / "ffmpeg.log"
        with open(errors, "wb") as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            ended = []
            late = threading.Timer(encode_limit(n, w, h), lambda: (ended.append(True), proc.kill()))         # a stuck encoder takes no more frames, so only another thread can end it
            late.daemon = True
            late.start()
            try:
                for i in range(0, n, 8):
                    chunk = (pictures[i:i + 8].clamp(0, 1) * 255.0).round_().to(torch.uint8).cpu().contiguous()
                    proc.stdin.write(memoryview(chunk.numpy()).cast("B"))
            except BrokenPipeError:
                pass                                         # ffmpeg stopped early; its log says why
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                proc.wait()
                late.cancel()
        if ended:
            raise ValueError("ffmpeg could not write the video: it stopped making progress and was ended")
        if proc.returncode != 0 or not target.exists():
            raise ValueError("ffmpeg could not write the video: "
                             + errors.read_text("utf-8", "replace").strip()[-900:])
        return target.read_bytes()
