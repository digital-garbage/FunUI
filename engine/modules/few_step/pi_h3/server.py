"""pi-H3 on the run: the file's tensors ride beside their layers, its own shifts and noise levels replace the chosen ones."""

import copy
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from backend.hooks import Addition
from . import adapter as ad

_kept = {}           # the parsed file, so a new seed or prompt does not read it again (CPU tensors)


def parsed(path, label):
    stamp = (str(path), os.path.getmtime(path), os.path.getsize(path))
    if _kept.get("stamp") != stamp:
        _kept.clear()
        _kept.update(stamp=stamp, adapter=ad.parse(path, label=label))
    return _kept["adapter"]


def layer_of(root, key):
    """(module, leaf) of a weight key `blocks.3.attn.out_proj.weight`."""
    name, _, leaf = key.rpartition(".")
    return root.get_submodule(name), leaf


class Replace:
    """A layer whose weight (and bias) the file replaces. The layer still runs; its answer moves `strength` of the way to what the
    file's tensors give, which for a linear layer or a norm scale is the same as blending the weights."""

    def __init__(self, layer):
        self.layer = layer
        self.tensors = {}                       # leaf -> tensor
        self.strength = 1.0
        self.cache = {}

    def fit(self, leaf, like):
        key = (leaf, like.device, like.dtype)
        if key not in self.cache:
            self.cache[key] = self.tensors[leaf].to(device=like.device, dtype=like.dtype)
        return self.cache[key]

    def hook(self, module, args, out):
        x = args[0]
        if hasattr(module, "in_features"):                 # a linear layer in any weight format: the file's own weight is plain, so it runs plainly
            old = getattr(module, "bias", None)
            b = self.fit("bias", x) if "bias" in self.tensors else None if old is None else old.to(device=x.device, dtype=x.dtype)
            if "weight" in self.tensors:
                new = F.linear(x, self.fit("weight", x), b)
            else:                                          # only the bias is replaced: the layer's own product stays
                new = out + (b if old is None else b - old.to(b)).to(out.dtype)
        elif isinstance(module, torch.nn.RMSNorm):
            new = F.rms_norm(x, module.normalized_shape, self.fit("weight", x), module.eps)
        else:
            raise ValueError(f"pi-H3 cannot replace the weights of a {type(module).__name__}")
        new = new.to(out.dtype)
        return new if self.strength >= 1.0 else out + self.strength * (new - out)


def install(run, adapter, denoiser, strength, sound):
    """Put the file beside the layers for this run. -> (layers replaced, layers with a pair)."""
    replaced = {}
    for key, tensor in adapter.full.items():
        layer, leaf = layer_of(denoiser, key)
        r = replaced.get(layer)
        if r is None:
            r = replaced[layer] = Replace(layer)
            r.strength = min(strength, sound) if "audio_out" in key else strength
            run.hooks.replace_output(layer, r.hook)
        r.tensors[leaf] = tensor
    for key, (a, b) in adapter.lora.items():
        layer, _ = layer_of(denoiser, key)
        run.hooks.additions.add(layer, Addition(down=a, up=b, scale=min(strength, sound) if "audio_out" in key else strength))
    return len(replaced), len(adapter.lora)


def install_head(run, adapter, denoiser) -> None:
    """A DWD file: the last step's final hidden states go through its pixel head, and those pixels are the picture (the video VAE is skipped)."""
    from . import dwd
    head = dwd.Head(adapter.dwd, 1e-5).load(adapter.dwd).eval().requires_grad_(False)
    state = run.hooks.state
    state.dwd = True
    last = len(denoiser.blocks) - 1

    def hook(i, x, inner):
        h = inner(x)
        if state.probing or not state.dwd or state.step < state.steps - 1:         # `dwd` is off while a streamed run only rereads a finished chunk
            return h
        bs = getattr(denoiser, "block_state", None)
        if bs is None:
            raise ValueError("pi-H3 DWD: the denoiser did not hand over its block state.")
        device = h.device
        head.to(device)
        try:
            with torch.no_grad():
                state.pixels = head.decode(h, bs["t_emb"], bs["mod_segments"], bs["layout"]).cpu()
        finally:
            head.to("cpu")
        return h

    run.hooks.add("block", lambda inner, i, x: hook(i, x, inner), block=last)


def sample(run) -> None:
    s = run.settings
    sha = s.get("adapter") or ""
    if not sha:
        raise ValueError("pi-H3: no adapter file is picked. Put one in the pi_h3 folder and pick it.")
    path = Path(run.ctx.model_file(sha))
    adapter = parsed(path, path.name)
    steps = int(s["steps"]) if str(s.get("steps", "auto")) in ("2", "4") else adapter.steps
    if steps not in ad.MAX_RAW_T:
        raise ValueError(f"{path.name}: the steps cannot be told from the file name; choose 2 or 4.")
    denoiser = run.model.denoiser
    ad.verify(adapter, denoiser)
    strength = min(max(float(s.get("strength", 1.0)), 0.0), 1.0)
    sound = min(max(float(s.get("sound_strength", 1.0)), 0.0), 1.0)
    full, pairs = install(run, adapter, denoiser, strength, sound)
    if adapter.dwd:
        install_head(run, adapter, denoiser)

    own = copy.copy(run.model.sampling)
    own.shift, own.audio_shift = ad.SHIFT_VIDEO, ad.SHIFT_AUDIO
    run.values["sampling"] = own
    grid = ad.schedule(ad.SHIFT_VIDEO, steps)
    run.hooks.add("schedule", lambda sigmas: grid.to(device=sigmas.device, dtype=sigmas.dtype))
    from backend.sampling import steppers
    run.values["stepper_wrap"] = lambda fn: steppers.STEPPERS["euler"]
    run.note(f"{adapter.label}, {steps} steps, {full} layers replaced and {pairs} with a pair"
             + (f", strength {strength:g}" if strength < 1.0 else "") + (f", sound {sound:g}" if sound < 1.0 else "")
             + f", {adapter.size / 2**30:.2f} GB; its own sampler and steps replace the chosen ones")
