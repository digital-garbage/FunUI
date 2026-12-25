"""Which of a LoRA's weights land on which layer of this model, and which cannot.

A native port of v5's matching (modules/loaders/lora/keys.py), which leaned on ComfyUI's key maps
(comfy/lora.py, comfy/utils.py unet_to_diffusers; GPL-3, ComfyUI authors). The lessons kept:
- Every naming dialect is tried, and every known training wrapper prefix; the keying that matches the
  most weights wins. An H3 adapter keyed `base_model.model.dit.*` matched nothing in v4, silently.
- A pair that matches by name but not by shape is dropped, never reshaped: a scrambled delta turns a
  render to NaN mid-way.
- The Diffusers layout of the H3 transformer is renamed, its Q, K and V aimed at their rows of the fused
  qkv weight, and the up-matrix of the gated MLP has its halves swapped (Diffusers keeps up before gate).
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

# (up, down) spellings of the two matrices, as the trainers write them. The first that a module has wins.
PAIRS = (
    (".lora_up.weight", ".lora_down.weight"),
    ("_lora.up.weight", "_lora.down.weight"),
    (".lora_B.weight", ".lora_A.weight"),
    (".lora.up.weight", ".lora.down.weight"),
    (".lora_B", ".lora_A"),
    (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
    (".lora_B.default.weight", ".lora_A.default.weight"),
)
# Other adapter kinds. Named so a file of them is told plainly that this FunUI does not apply them yet.
OTHER = (".hada_w1_a", ".hada_t1", ".lokr_w1", ".lokr_w1_a", ".lokr_w2", ".lokr_t2", ".diff", ".diff_b", ".w_norm", ".set_weight",
         ".oft_blocks", ".a1.weight", ".lora_mid.weight", ".dora_scale", ".lora_magnitude_vector")

def _marked(key: str, mark: str) -> bool:
    """The mark is a whole tail piece of the key: ".diff" is that, ".diffusion_model" is not."""
    at = key.find(mark)
    while at >= 0:
        end = at + len(mark)
        if end == len(key) or key[end] == ".":
            return True
        at = key.find(mark, at + 1)
    return False


# (prefix, replacement), tried on every module name.
REKEY = (
    ("transformer.", ""), ("diffusion_model.", ""), ("model.diffusion_model.", ""),
    ("base_model.model.", ""), ("base_model.model.dit.", ""), ("base_model.model.diffusion_model.", ""),
    ("lora_model.", ""), ("net.", ""),
    ("base_model.model.dit.", "diffusion_model."), ("base_model.model.", "diffusion_model."),
    ("dit.", "diffusion_model."), ("model.dit.", "diffusion_model."), ("transformer.", "diffusion_model."),
)


@dataclass
class Pair:
    up: torch.Tensor
    down: torch.Tensor
    alpha: Optional[float] = None
    rows: Optional[Tuple[int, int]] = None     # (start, length) inside a fused output


@dataclass
class Spec:
    """A LoHa, LoKr or OFT on one layer: the file's tensors for it."""

    kind: str
    tensors: Dict[str, torch.Tensor]
    alpha: Optional[float] = None
    rows: Optional[Tuple[int, int]] = None          # always None: these never aim at a part of a fused layer

    def fits(self, layer) -> bool:
        out, width = _shape(layer)
        t = self.tensors
        if self.kind == "loha":
            return t["hada_w1_a"].shape[0] == out and t["hada_w1_b"].shape[1] == width and t["hada_w2_a"].shape[0] == out and t["hada_w2_b"].shape[1] == width
        if self.kind == "lokr":
            w1, w2 = self.lokr_parts()
            return w1.shape[0] * w2.shape[0] == out and w1.shape[1] * w2.shape[1] == width
        blocks = t["oft_blocks"]
        return blocks.ndim == 3 and blocks.shape[0] * blocks.shape[1] == out and blocks.shape[1] == blocks.shape[2]

    def lokr_parts(self):
        """(w1, w2) with every low-rank half built. The file's alpha over its rank counts once for the product, however many halves are low-rank."""
        t = self.tensors
        w1 = t["lokr_w1"] if "lokr_w1" in t else t["lokr_w1_a"] @ t["lokr_w1_b"]
        w2 = t["lokr_w2"] if "lokr_w2" in t else t["lokr_w2_a"] @ t["lokr_w2_b"]
        low = next((t[k] for k in ("lokr_w2_b", "lokr_w1_b") if k in t), None)
        if self.alpha and low is not None:
            w1 = w1 * (self.alpha / low.shape[0])
        return w1, w2.flatten(1)                 # a convolution's kernel sides ride with its inputs

    def addition(self, strength: float, layer=None):
        """What rides beside the layer for this run."""
        from backend import adapters
        conv = layer if isinstance(layer, torch.nn.modules.conv._ConvNd) else None
        t = {k: v.float() for k, v in self.tensors.items()}
        if self.kind == "loha":
            scale = strength * (self.alpha / t["hada_w1_b"].shape[0] if self.alpha else 1.0)
            return adapters.Weighted(lambda: adapters.loha_weight(t["hada_w1_a"], t["hada_w1_b"], t["hada_w2_a"], t["hada_w2_b"]), scale, conv)
        if self.kind == "lokr":
            w1, w2 = Spec(self.kind, t, self.alpha).lokr_parts()
            return adapters.Weighted(lambda: adapters.lokr_weight(w1, w2), strength, conv)
        return adapters.Rotation(t["oft_blocks"], float(self.alpha or 0.0), strength, conv)


SPEC_KEYS = {"loha": ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"), "lokr": ("lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b"),
             "oft": ("oft_blocks",)}


def specs_of(lora: Dict[str, torch.Tensor]) -> Dict[str, Spec]:
    """The LoHa, LoKr and OFT modules of a file by module name (the Tucker variants are not read, so they count as not applied)."""
    out: Dict[str, Spec] = {}
    for key in lora:
        base, _, leaf = key.rpartition(".")
        for kind, names in SPEC_KEYS.items():
            if leaf in names and base not in out:
                tensors = {n: lora[f"{base}.{n}"] for n in names if f"{base}.{n}" in lora}
                if f"{base}.lokr_t2" in lora or f"{base}.hada_t1" in lora or f"{base}.hada_t2" in lora:
                    break
                ok = (all(n in tensors for n in names) if kind != "lokr"
                      else ("lokr_w1" in tensors or {"lokr_w1_a", "lokr_w1_b"} <= set(tensors)) and ("lokr_w2" in tensors or {"lokr_w2_a", "lokr_w2_b"} <= set(tensors)))
                if ok and not (kind == "oft" and tensors["oft_blocks"].ndim != 3):
                    a = lora.get(f"{base}.alpha")
                    out[base] = Spec(kind, tensors, float(a.item() if hasattr(a, "item") else a) if a is not None else None)
                break
    return out


def split(lora: Dict[str, torch.Tensor]) -> Tuple[Dict[str, Pair], int]:
    """-> ({module name: Pair}, how many modules are of an adapter kind not applied here)."""
    pairs: Dict[str, Pair] = {}
    used = set()
    for key in lora:
        for up, down in PAIRS:
            if key.endswith(up):
                base = key[: -len(up)]
                if base + down in lora and base not in pairs:
                    pairs[base] = Pair(lora[key], lora[base + down])
                    used.update((key, base + down))
                break
    for base, pair in pairs.items():
        a = lora.get(base + ".alpha")
        if a is not None:
            pair.alpha = float(a.item() if hasattr(a, "item") else a)
    other, specs = set(), specs_of(lora)
    for key in lora:
        for mark in OTHER:
            if _marked(key, mark):
                base = key.split(mark)[0]
                if base in specs:
                    break
                if mark in (".lora_mid.weight", ".dora_scale", ".lora_magnitude_vector") and base in pairs:
                    pairs.pop(base)                         # LoCon mid or DoRA: not a plain pair, so not applied half-way
                other.add(base)
                break
    return pairs, len(other)


# --- the model's own names, and the other names a LoRA may use for them -------------------------------------------

def layers(module: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    """Layers with a weight a LoRA can aim at: linear (plain or quantized) and convolution layers."""
    out = {}
    for name, m in module.named_modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.modules.conv._ConvNd)) or (
                hasattr(m, "in_features") and hasattr(m, "out_features") and hasattr(m, "weight")):
            out[name] = m
    return out


def _us(name: str) -> str:
    return name.replace(".", "_")


def key_map(components: Dict[str, torch.nn.Module], family: str) -> Dict[str, Tuple[str, str]]:
    """LoRA module name -> (component, layer name)."""
    out: Dict[str, Tuple[str, str]] = {}
    den = components.get("denoiser")
    if den is not None:
        for name in layers(den):
            for alias in (name, f"diffusion_model.{name}", f"lora_unet_{_us(name)}"):
                out.setdefault(alias, ("denoiser", name))
        if family == "sd15":
            for diff, ldm in sd_unet_diffusers().items():
                if ldm in out:
                    target = out[ldm]
                    out.setdefault(f"lora_unet_{_us(diff)}", target)
                    out.setdefault(f"lycoris_{_us(diff)}", target)
                    proc = diff.replace(".to_", ".processor.to_")
                    if proc.endswith(".to_out.0"):
                        proc = proc[:-2]
                    for p in ("", "unet."):
                        out.setdefault(p + proc, target)
                        out.setdefault(p + diff, target)             # PEFT and Kohya's Diffusers saving write the attention without ".processor"
    te = components.get("text_encoder")
    if te is not None:
        for name in layers(te):
            for alias in (f"text_encoders.{name}", f"text_encoder.{name}", f"lora_te_{_us(name)}", f"lora_te1_{_us(name)}"):
                out.setdefault(alias, ("text_encoder", name))
            if family == "sd15":
                out.setdefault(f"text_encoders.clip_l.transformer.{name}", ("text_encoder", name))
    return out


def sd_unet_diffusers() -> Dict[str, str]:
    """Diffusers module name -> LDM module name for the SD 1.5 UNet (layers with weights only)."""
    resnet = {"in_layers.2": "conv1", "emb_layers.1": "time_emb_proj", "out_layers.3": "conv2",
              "skip_connection": "conv_shortcut"}
    attn = ("proj_in", "proj_out")
    tblock = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_k", "attn2.to_v",
              "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")
    res, mult = [2, 2, 2, 2], [1, 2, 4, 4]
    depth, depth_out = [1, 1, 1, 1, 1, 1, 0, 0], [1] * 9 + [0] * 3
    m = {}
    for x in range(len(mult)):
        n = 1 + (res[x] + 1) * x
        for i in range(res[x]):
            for ldm, d in resnet.items():
                m[f"down_blocks.{x}.resnets.{i}.{d}"] = f"input_blocks.{n}.0.{ldm}"
            if depth.pop(0):
                for b in attn:
                    m[f"down_blocks.{x}.attentions.{i}.{b}"] = f"input_blocks.{n}.1.{b}"
                for b in tblock:
                    m[f"down_blocks.{x}.attentions.{i}.transformer_blocks.0.{b}"] = f"input_blocks.{n}.1.transformer_blocks.0.{b}"
            n += 1
        m[f"down_blocks.{x}.downsamplers.0.conv"] = f"input_blocks.{n}.0.op"
    for b in attn:
        m[f"mid_block.attentions.0.{b}"] = f"middle_block.1.{b}"
    for b in tblock:
        m[f"mid_block.attentions.0.transformer_blocks.0.{b}"] = f"middle_block.1.transformer_blocks.0.{b}"
    for i, n in enumerate((0, 2)):
        for ldm, d in resnet.items():
            m[f"mid_block.resnets.{i}.{d}"] = f"middle_block.{n}.{ldm}"
    rres = list(reversed(res))
    for x in range(len(mult)):
        n = (rres[x] + 1) * x
        count = rres[x] + 1
        for i in range(count):
            c = 1
            for ldm, d in resnet.items():
                m[f"up_blocks.{x}.resnets.{i}.{d}"] = f"output_blocks.{n}.0.{ldm}"
            if depth_out.pop():
                c += 1
                for b in attn:
                    m[f"up_blocks.{x}.attentions.{i}.{b}"] = f"output_blocks.{n}.1.{b}"
                for b in tblock:
                    m[f"up_blocks.{x}.attentions.{i}.transformer_blocks.0.{b}"] = f"output_blocks.{n}.1.transformer_blocks.0.{b}"
            if i == count - 1:
                m[f"up_blocks.{x}.upsamplers.0.conv"] = f"output_blocks.{n}.{c}.conv"
            n += 1
    m.update({"conv_in": "input_blocks.0.0", "conv_out": "out.2", "time_embedding.linear_1": "time_embed.0",
              "time_embedding.linear_2": "time_embed.2"})
    return m


# --- the Diffusers layout of the H3 transformer ----------------------------------------------------------------

_DIFFUSERS = re.compile(r"(^|\.)(transformer_blocks|refiner_blocks)\.\d+\.")
_WRAPPER = re.compile(r"^.*?(?=(?:token_refiner\.)?(?:transformer_blocks|refiner_blocks)\.\d+\.)")
_SUFFIX = (("attn.to_out.0", "attn.out_proj"), ("ff.net.0.proj", "mlp.fc1"), ("ff.net.2", "mlp.fc2"),
           ("attn.to_out", "attn.out_proj"), ("ff.fc_in", "mlp.fc1"), ("ff.fc_out", "mlp.fc2"))      # the second three: FastVideo's names (Mix Forcing)
_QKV = ("to_q", "to_k", "to_v")


def h3_from_diffusers(pairs: Dict[str, Pair], fused_rows) -> Tuple[Dict[str, Pair], int]:
    """Pairs named after the Diffusers H3 layout, renamed to the native one. -> (pairs, modules with no place).
    Q, K and V each land on their own rows of the fused qkv_proj; `fused_rows(name)` is that layer's height, so a
    file that trains only some of the three still finds each one's offset (equal thirds)."""
    if not any(_DIFFUSERS.search(k) for k in pairs):
        return pairs, 0
    out, parts, lost = {}, {}, 0
    for k, p in pairs.items():
        if not _DIFFUSERS.search(k):
            out[k] = p
            continue
        mod = _WRAPPER.sub("", k, count=1)
        mod = mod.replace("transformer_blocks.", "blocks.").replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
        for old, new in _SUFFIX:
            if mod.endswith(old):
                mod = mod[: -len(old)] + new
                break
        if mod.endswith(".mlp.fc1"):
            half = p.up.shape[0] // 2
            p = Pair(torch.cat((p.up[half:], p.up[:half]), 0), p.down, p.alpha)
        part = next((q for q in _QKV if mod.endswith(f".attn.{q}")), None)
        if part is not None:
            parts[(mod[: -len(part)] + "qkv_proj", part)] = p
            continue
        out[mod] = p
    for (base, part), p in parts.items():
        heights = [parts[(base, q)].up.shape[0] if (base, q) in parts else None for q in _QKV]
        if None in heights:
            rows = fused_rows(base)
            if not rows or rows % 3 or any(h not in (None, rows // 3) for h in heights):
                lost += 1
                continue
            heights = [rows // 3] * 3
        start = sum(heights[: _QKV.index(part)])
        out[f"{base}@{part}"] = Pair(p.up, p.down, p.alpha, rows=(start, int(p.up.shape[0])))
    return out, lost


# --- matching ---------------------------------------------------------------------------------------------------

@dataclass
class Match:
    found: List[Tuple[str, str, Pair]]         # (component, layer name, pair)
    how: str                                   # which keying won
    dropped: int                               # matched by name, wrong shape
    unplaced: int                              # no layer of this model has the name
    other: int                                 # adapter kinds not applied here
    removed: int = 0                           # modules of blocks this shorter model was made without


def _shape(layer) -> Tuple[int, int]:
    """(output rows, input width) of the weight a plain LoRA pair has to make for this layer."""
    if isinstance(layer, torch.nn.modules.conv._ConvNd):
        k = 1
        for s in layer.kernel_size:
            k *= s
        return layer.out_channels, layer.in_channels // layer.groups * k
    if isinstance(layer, torch.nn.Linear):
        return layer.out_features, layer.in_features
    return int(layer.out_features), int(layer.in_features)


def _fits(layer, p) -> bool:
    if isinstance(p, Spec):
        return p.fits(layer)
    out, width = _shape(layer)
    up_rows, rank = int(p.up.shape[0]), int(p.up.flatten(1).shape[1])
    if int(p.down.shape[0]) != rank or int(p.down.flatten(1).shape[1]) != width:
        return False
    if p.rows is not None:
        start, length = p.rows
        return up_rows == length and start + length <= out
    return up_rows == out


_BLOCK_NUMBER = re.compile(r"(token_refiner[._])?((?:transformer_)?blocks[._])(\d+)(?=[._])")


def renumbered(lora: Dict[str, torch.Tensor], den) -> Tuple[Dict[str, torch.Tensor], int]:
    """A file made for the full model, for a shorter one that was made by taking blocks out of it (`dropped_blocks`): every block number becomes
    the one that block has now, and what was made for a block that is gone is left out. -> (the file's tensors, how many modules were left out).
    A file with no block number beyond the shorter model's last one was made for the shorter model, and stays as it is."""
    dropped, count = sorted(getattr(den, "dropped_blocks", ())), len(getattr(den, "blocks", ()))
    if not dropped:
        return lora, 0
    numbers = {key: (int(m[3]) if m and not m[1] else None) for key, m in ((k, _BLOCK_NUMBER.search(k)) for k in lora)}
    if max((n for n in numbers.values() if n is not None), default=0) < count:
        return lora, 0
    out, gone = {}, set()
    for key, tensor in lora.items():
        n = numbers[key]
        if n in dropped:
            gone.add(re.split(r"\.(?:lora|hada|lokr|oft|alpha|dora|diff)", key)[0])
            continue
        out[key if n is None else _BLOCK_NUMBER.sub(lambda m: f"{m[2]}{n - sum(d < n for d in dropped)}", key, count=1)] = tensor
    return out, len(gone)


def match(lora: Dict[str, torch.Tensor], components: Dict[str, torch.nn.Module], family: str) -> Match:
    den = components.get("denoiser")
    lora, removed = renumbered(lora, den)
    pairs, other = split(lora)
    lost = 0
    if family in ("h3", "h3_image") and den is not None:          # the same layers under the same names
        found = layers(den)
        pairs, lost = h3_from_diffusers(pairs, lambda base: _shape(found[base])[0] if base in found else None)
    pairs = {**pairs, **specs_of(lora)}
    names = key_map(components, family)
    all_layers = {c: layers(m) for c, m in components.items() if m is not None}

    def look(variant):
        hits = []
        for name, p in variant.items():
            base, _, part = name.partition("@")
            target = names.get(base)
            if target is not None:
                hits.append((target[0], target[1], p))
        return hits

    best, how = look(pairs), "as-is"
    for prefix, repl in REKEY:
        if not any(k.startswith(prefix) for k in pairs):
            continue
        variant = {(repl + k[len(prefix):] if k.startswith(prefix) else k): v for k, v in pairs.items()}
        got = look(variant)
        if len(got) > len(best):
            best, how = got, f"{prefix} -> {repl or '(none)'}"
    good = [(c, n, p) for c, n, p in best if _fits(all_layers[c][n], p)]
    return Match(good, how, len(best) - len(good), len(pairs) - len(best) + lost, other, removed)
