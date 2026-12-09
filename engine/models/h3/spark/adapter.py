"""Reading a SparkStreamer adapter file (`adapter.pt`) into LoRA factors per role and the RoLA weights per block.

The file is a torch archive holding `{"metadata": ..., "state": ...}` in the PEFT naming of the Diffusers H3 (`to_q`, `to_k`, `to_v`,
`to_out.0`, `ff.net.0.proj`, `ff.net.2`), rank 384, with two sets: the main one, and the "context" one (the authors' writer, run on
the pass that commits a finished chunk). It is read with `weights_only` and memory-mapped, so a pickle in it cannot run and the
8 GB are not read until used. Names are turned into this app's own layer names; the MLP's first layer stores [up, gate] there and
[gate, up] here.
"""

from dataclasses import dataclass, field
import re

import torch

from .rola import RolaWeights

ROLES = ("main", "context")
_MODULE = re.compile(r"^(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)$")
_QKV = {"attn.to_q": 0, "attn.to_k": 1, "attn.to_v": 2}
_DENSE = {"attn.to_out.0": "attn.out_proj", "ff.net.0.proj": "mlp.fc1", "ff.net.2": "mlp.fc2"}
_KEY = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_(?P<factor>[AB])(?P<ctx>\.context)?\.weight$")
_ROLA = re.compile(r"^base_model\.model\.transformer_blocks\.(?P<i>\d+)\.attn\.(?P<which>rola|rola_context)\.(?P<name>gate_bias|gate_proj\.weight|proj_q\.weight|proj_k\.weight)$")
SCHEMA = "sparkstreamer.minimax-h3-lora.v1"


@dataclass
class Factor:
    a: torch.Tensor                 # [r, in]
    b: torch.Tensor                 # [out, r]
    qkv_index: int | None = None


@dataclass
class SparkAdapter:
    label: str
    rank: int
    alpha: float
    chunk_latents: int
    rola_config: dict
    lora: dict = field(default_factory=lambda: {r: {} for r in ROLES})        # role -> native layer -> [Factor]
    rola: dict = field(default_factory=lambda: {r: {} for r in ROLES})        # role -> block index -> RolaWeights

    @property
    def scale(self):
        return self.alpha / self.rank


def native_target(module):
    m = _MODULE.fullmatch(module)
    if m is None:
        raise ValueError(f"Unknown adapter module: {module}")
    base = ("blocks." if m[1] == "transformer_blocks" else "token_refiner.blocks.") + m[2]
    if m[3] in _QKV:
        return f"{base}.attn.qkv_proj", _QKV[m[3]]
    if m[3] not in _DENSE:
        raise ValueError(f"Unknown adapter projection: {module}")
    return f"{base}.{_DENSE[m[3]]}", None


def load_archive(path):
    return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)


def parse(archive, label="adapter", chunk_latents=5):
    """The SparkAdapter in an archive already loaded (a dict with `metadata` and `state`)."""
    meta, state = archive["metadata"], archive["state"]
    if meta.get("schema") != SCHEMA:
        raise ValueError("Not a SparkStreamer adapter file.")
    out = SparkAdapter(label, int(meta["rank"]), float(meta["alpha"]), chunk_latents, dict((meta.get("rola") or {}).get("config") or {}))
    partial = {}
    for key, tensor in state.items():
        m = _KEY.fullmatch(key)
        if m is not None:
            role = "context" if m["ctx"] else "main"
            partial.setdefault((role, m["module"]), {})[m["factor"]] = tensor
            continue
        m = _ROLA.fullmatch(key)
        if m is not None:
            role = "context" if m["which"] == "rola_context" else "main"
            partial.setdefault((role, "rola", int(m["i"])), {})[m["name"]] = tensor
            continue
        raise ValueError(f"Unexpected key in the adapter file: {key}")
    for ident, parts in partial.items():
        if ident[1] == "rola":
            need = {"gate_bias", "gate_proj.weight", "proj_q.weight", "proj_k.weight"}
            if set(parts) != need:
                raise ValueError(f"RoLA weights of block {ident[2]} are incomplete")
            out.rola[ident[0]][ident[2]] = RolaWeights(parts["proj_q.weight"], parts["proj_k.weight"], parts["gate_proj.weight"], parts["gate_bias"])
            continue
        role, module = ident
        if set(parts) != {"A", "B"} or parts["A"].shape[0] != parts["B"].shape[1]:
            raise ValueError(f"Invalid factor pair for {module}")
        name, qkv = native_target(module)
        b = parts["B"]
        if name.endswith(".mlp.fc1"):
            b = torch.cat(b.chunk(2, dim=0)[::-1], dim=0)
        out.lora[role].setdefault(name, []).append(Factor(parts["A"], b, qkv))
    for role in ROLES:
        for name, factors in out.lora[role].items():
            want = 3 if name.endswith("qkv_proj") else 1
            if len(factors) != want:
                raise ValueError(f"The adapter has {len(factors)} factors for {name}, expected {want}")
            factors.sort(key=lambda f: -1 if f.qkv_index is None else f.qkv_index)
    return out


def verify(adapter, denoiser):
    """Raise, in plain words, unless the main set fits the loaded H3 layer for layer."""
    layers = adapter.lora["main"]
    for name, factors in layers.items():
        try:
            module = denoiser.get_submodule(name)
        except AttributeError:
            raise ValueError(f"The adapter has a layer this model does not: {name}") from None
        for f in factors:
            width = module.out_features // (3 if f.qkv_index is not None else 1)
            if f.a.shape[1] != module.in_features or f.b.shape[0] != width:
                raise ValueError(f"The adapter does not fit {name}: it was made for another H3 variant")
    for i in adapter.rola["main"]:
        if i >= len(denoiser.blocks):
            raise ValueError(f"The adapter has RoLA weights for block {i}, which this model does not have")
