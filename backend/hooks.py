"""The hook points of one run, and the weight additions it carries.

Everything here belongs to one job: a fresh `RunHooks` is made for each, modules
register on it, the model's run calls through it, and `close()` takes every
trace away when the job ends, however it ends. Weights are never changed: a
weight addition (a LoRA, say) rides beside a layer as a forward hook, and the
hook is removed at the end of the run.

Two kinds of point (contract section 7):
- lists, called in order: `step_before`, `step_after`, `guidance_pre`, `guidance_post`, `schedule`;
- wrappers, which chain: `run`, `loop`, `prepare`, `model_call`, `guidance`, `block`, `attention`,
  `denoise_mask`. A wrapper is written as if it were alone: `hook(call, *args)` does its work and
  calls `call(*args)` for the rest of the chain. The first registered is the outermost.
"""

import contextlib
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from backend.attention import with_bias
from shared.vocab import HOOK_POINTS

LISTS = frozenset({"step_before", "step_after", "guidance_pre", "guidance_post", "schedule"})
WRAPPERS = HOOK_POINTS - LISTS


@dataclass
class RunState:
    """What a hook may want to know about where the run is. The model's run keeps it current."""

    step: int = 0
    steps: int = 0
    sigma: Optional[torch.Tensor] = None
    stage: str = ""                  # "", or the name of a stage when a run splits into several
    stream: str = ""                 # "video", "audio" or "picture" when a call is for one stream
    device: Optional[torch.device] = None
    attention: str = "sdpa"             # the attention provider the job asked for (backend/attention.py)
    dtype: Optional[torch.dtype] = None
    # The model's answer split into its streams: video_of(x) -> (video, rebuild), rebuild(video) giving the whole
    # answer back with the other streams untouched. A model with one plain latent leaves the default.
    video_of: Callable = field(default=lambda x: (x, lambda v: v))
    payload: Any = None              # the model's own per-run inputs (H3: text token tags, and `layout`, the rows of each part of the stream), for hooks that need them
    pinned: bool = False             # a module forces which words the model reads for this call (Step merging's simultaneous actions): nothing else swaps them
    probing: bool = False            # an extra model call a measuring feature makes on its own: other measurements and nudges stand aside
    sigmas: Any = None               # the run's final noise levels, after every schedule hook
    stage_sigmas: Any = None         # the noise levels of the stage that runs now (Two stages gives each stage its own); None where a model has no stages
    suggesting: bool = False         # a second answer to this step with ideas behind the prompt ("Suggest beside your prompt"): `probing` is set too, so nothing is measured, but what steers the clip steers this answer as well
    negative: bool = False           # the call that runs now answers the negative prompt (only where the prompt and the negative get calls of their own)
    reading: bool = False            # a finished chunk is read again for Streaming's cache: the answer is thrown away, so this is not a step of the clip
    dwd: bool = False                # a module makes the picture itself, from the last step: the VAE decode must find `pixels`
    pixels: Any = None               # [F, H, W, 3] in 0..1 a module made from the last step in place of the VAE decode (DWD pi-H3)
    block_map: Any = None            # the saved block map of this model (Block map), for features that act block by block

    def fit(self, tensor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """A hook's own tensor, moved to the device and dtype of the one it meets."""
        return tensor.to(device=like.device, dtype=like.dtype)


class RunHooks:
    def __init__(self):
        self.points: Dict[str, List[Callable]] = {}
        self.blocks: Dict[int, List[Callable]] = {}        # block(i) wrappers for one block; None key: every block
        self.state = RunState()
        self.motion_adapter: Optional[Callable] = None
        self.interpret: Optional[Callable] = None             # fn(words, main) -> words: the positive text after any per-step edits (H3: refined, LTX: as the text encoder gives it)
        self.text_edits: List[Callable] = []                 # fn(embeds [1, S, C]) -> embeds: changes the words the model reads, each model call
        self.text_switch: Optional[Callable] = None          # fn(step, steps, embeds) -> (embeds, token tags) to read at this step instead, or None
        self.text_more: Optional[Callable] = None            # fn(embeds) -> (embeds, token tags): the same prompt with rows added behind it, for this call only, or None
        self.additions = WeightAdditions()
        self.merged: List[torch.nn.Module] = []
        self.merge_key: List[tuple] = []                              # (file, strength) of every change that may be folded in: what the merged weights are made of
        self.merges: Dict[torch.nn.Module, List["Addition"]] = {}     # changes that may be folded into an int8 layer's weights while the model runs

    # --- registering ---------------------------------------------------------------------------------------
    def add(self, point: str, fn: Callable, block: Optional[int] = None) -> None:
        if point not in HOOK_POINTS:
            raise ValueError(f"{point!r} is no hook point.")
        if point == "block":
            self.blocks.setdefault(block, []).append(fn)
            return
        if block is not None:
            raise ValueError("Only the block point takes a block number.")
        self.points.setdefault(point, []).append(fn)

    def has(self, point: str) -> bool:
        return bool(self.blocks) if point == "block" else bool(self.points.get(point))

    # --- calling -------------------------------------------------------------------------------------------
    def stepper(self, before: Callable = None, after: Callable = None, sampling=None, seed=None) -> Dict[str, List[Callable]]:
        """The dict the step loops take. The model's own progress and cancel hooks go first, then the modules',
        and the run state follows every step. `sampling` (the model's noise-level math) and `seed` are for the samplers that
        add fresh noise or need to know whether the model is a rectified flow."""
        state = self.state

        def track(i, sigma, x):
            state.step, state.sigma = i, sigma
        return {"video_of": lambda x: state.video_of(x), "state": state, "sampling": sampling, "seed": seed,
                "step_before": [track] + ([before] if before else []) + list(self.points.get("step_before", ())),
                "step_after": ([after] if after else []) + list(self.points.get("step_after", ()))}

    def guidance(self) -> Dict[str, List[Callable]]:
        return {k: list(self.points.get(k, ())) for k in ("guidance_pre", "guidance", "guidance_post")}

    def schedule(self, sigmas: torch.Tensor) -> torch.Tensor:
        for hook in self.points.get("schedule", ()):
            changed = hook(sigmas)
            sigmas = changed if changed is not None else sigmas
        self.state.sigmas = sigmas
        return sigmas

    def wrap(self, point: str, inner: Callable) -> Callable:
        """`inner` with every hook at `point` around it; `inner` itself when there are none."""
        if point not in WRAPPERS or point == "block":
            raise ValueError(f"{point!r} is not a wrapping point.")
        hooks = self.points.get(point, ())
        return _chain(hooks, with_bias(inner) if point == "attention" and hooks else inner)

    def wrap_block(self, i: int, inner: Callable) -> Callable:
        return _chain(list(self.blocks.get(None, ())) + list(self.blocks.get(i, ())), inner, i)

    def replace_output(self, layer, hook) -> None:
        """`hook` gives this layer another answer than its own weights do (an adapter file that brings the layer's weights). It goes first in line,
        so every LoRA on the layer still adds to that answer. Changes waiting to be folded into the layer's weights ride beside it instead:
        the hook does not read those weights."""
        waiting = self.merges.pop(layer, [])
        for addition in waiting:
            self.additions.add(layer, addition)
        if waiting:
            self.merge_key.append(("beside", len(self.merge_key)))         # merged weights made without this layer are not those of the same files
        self.additions.handles.append(layer.register_forward_hook(hook, prepend=True))

    def merge_in(self, device, room: bool = True, state: Optional[dict] = None, part=None) -> int:
        """Fold the pending changes into their layers' weights (how many layers); where `room` is False (the model is only partly on the card) they
        ride beside the layers as before.

        With `state` (a dict kept on the model) and `part` (the memory manager's entry of the model part) the merge becomes the part's home copy: the
        part goes to and from the card as before, carrying the merged weights, so a later run with the same files and strengths (the same `merge_key`)
        finds them in place (the result is negative: how many layers it did not touch). The files' weights stay where they were, untouched, for
        `merge_restore`. Without them, `merge_out` undoes the merge at the end of the run."""
        pending, self.merges = self.merges, {}
        WEIGHTS["epoch"] += 1
        key = tuple(self.merge_key)
        if state is not None and room and pending and state.get("key") == key and state.get("layers") and all(l.merge_holds() for l in state["layers"]):
            return -len(state["layers"])
        if state is not None:
            self.merge_restore(state)
        done = 0
        kept = []
        for layer, items in pending.items():
            if room and hasattr(layer, "merge_low_rank"):
                layer.merge_low_rank([(a.down, a.up.float() * a.scale, a.rows) for a in items], device, keep=part is None)
                (kept if state is not None else self.merged).append(layer)
                done += 1
            else:
                for a in items:
                    self.additions.add(layer, a)
        if state is not None:
            state["key"], state["layers"], state["part"] = key, kept, part
            if part is not None and kept:
                _rehome(state, part, kept)
        return done

    @staticmethod
    def merge_restore(state: dict) -> None:
        """The weights as the files hold them: any merge a run left in the model is taken out."""
        WEIGHTS["epoch"] += 1
        part, homes = state.get("part"), state.get("homes") or {}
        for layer in state.get("layers") or []:
            layer.restore_merge()
        if part is not None and homes:
            for entry, original in homes.items():
                if original is None:
                    part.home_tensors.pop(entry, None)
                else:
                    part.home_tensors[entry] = original
            names = {id(m): path for path, m in part.module.named_modules()}
            for layer in state.get("layers") or []:
                path = names.get(id(layer))
                if path is None or (path, "b", "weight") not in homes or getattr(layer, "_source", None) is not None:
                    continue
                d = layer.draft
                again = None if d is None else tuple(homes.get((path + ".draft", "b", n)) for n in ("weight", "weight_scale", "weight_scale_2"))
                layer.put_back(homes[(path, "b", "weight")], homes[(path, "b", "weight_scale")], None if again is None or None in again else again)
                if again is not None and None in again:
                    layer.add_fp4_draft(layer.weight.device)          # the draft was not kept at home: made again from the file's weights
        state["key"], state["layers"], state["part"], state["homes"] = None, [], None, {}

    def merge_out(self) -> None:
        WEIGHTS["epoch"] += 1
        for layer in self.merged:
            layer.restore_merge()
        self.merged.clear()

    def close(self) -> None:
        """The end of the run: every hook and every weight addition is gone."""
        self.merge_out()
        self.additions.detach()
        self.points.clear()
        self.blocks.clear()
        self.motion_adapter = None
        self.interpret = None
        self.text_edits.clear()
        self.text_switch = None
        self.text_more = None


def _chain(hooks, inner: Callable, *lead) -> Callable:
    call = inner
    for hook in reversed(list(hooks)):
        call = (lambda h, rest: (lambda *a, **kw: h(rest, *lead, *a, **kw)))(hook, call)
    return call


# --- weight additions ----------------------------------------------------------------------------------------

UNSPLIT = 0                         # the stage of a run made in one piece: an addition meant for either stage acts in all of it


@dataclass
class Addition:
    """out += scale * up(down(x)) on a layer, optionally only on rows [start, start + length) of its output."""

    down: torch.Tensor
    up: torch.Tensor
    scale: float
    rows: Optional[tuple] = None           # (start, length)
    stage: Optional[int] = None            # None: always. 1 or 2: only while that stage of Two stages runs
    seq: Any = None                        # a holder with .start and .end: acts on those rows of the sequence only (the CodecOPSD LoRA: the reference rows)
    cache: Dict[Any, tuple] = field(default_factory=dict)

    def tensors(self, like: torch.Tensor):
        key = (like.device, like.dtype)
        got = self.cache.get(key)
        if got is None:
            got = (self.down.to(device=like.device, dtype=like.dtype), (self.up.to(device=like.device).float() * self.scale).to(dtype=like.dtype))   # the strength is folded into `up` once, not multiplied into a full-size tensor each step
            if len(self.cache) >= 8:
                self.cache.clear()             # a copy for each card and type in use; more than that is a layer that changed type, and the old ones go
            self.cache[key] = got
        return got


WEIGHTS = {"epoch": 0}              # raised whenever a merge writes into or takes out of layer weights: a copy of the weights made before is out of date


ROWS = threading.local()            # offset: the first row of the sequence the calling thread holds (several cards each hold a part)


@contextlib.contextmanager
def row_offset(first: int):
    before = getattr(ROWS, "offset", 0)
    ROWS.offset = first
    try:
        yield
    finally:
        ROWS.offset = before


class RowSpan:
    """The rows of the sequence a row-limited addition acts on, set by the model for each call (start None: none this call)."""

    def __init__(self):
        self.start = self.end = None


class WeightAdditions:
    """Low-rank additions beside layers, as forward hooks. The layer's own weights are never touched, so a quantized
    or file-backed weight stays as it is, and removing the hooks restores the model exactly."""

    def __init__(self):
        self.by_layer: Dict[torch.nn.Module, List[Addition]] = {}
        self.handles = []
        self.current: Optional[int] = None     # the stage of Two stages that is running (1 or 2), UNSPLIT for a run made in one piece; None outside a run

    def add(self, layer: torch.nn.Module, addition: Addition) -> None:
        if layer not in self.by_layer:
            self.by_layer[layer] = []
            self.handles.append(layer.register_forward_hook(_make_hook(layer, self.by_layer[layer], self)))
        self.by_layer[layer].append(addition)

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_layer.values())

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.by_layer.clear()


def _rehome(state: dict, part, layers) -> None:
    """The merged tensors become the part's home copies (in host memory); the files' tensors are kept in `state` to give back."""
    names = {id(m): path for path, m in part.module.named_modules()}
    homes = state.setdefault("homes", {})
    for layer in layers:
        if getattr(layer, "_source", None) is not None:
            continue                                       # made from the file's weight: nothing of an earlier weight is kept, and the part's home copies are taken again afterwards
        path = names.get(id(layer))
        if path is None:
            continue
        entries = {(path, "b", "weight"): layer.weight, (path, "b", "weight_scale"): layer.weight_scale}
        if layer.draft is not None:
            for n in ("weight", "weight_scale", "weight_scale_2"):
                entries[(path + ".draft", "b", n)] = getattr(layer.draft, n)
        for entry, tensor in entries.items():
            homes.setdefault(entry, part.home_tensors.get(entry))
            part.home_tensors[entry] = tensor.detach().to(part.home)


def _make_hook(layer, additions: List[Addition], owner=None):
    conv = isinstance(layer, torch.nn.modules.conv._ConvNd)

    def hook(_module, args, out):
        x = args[0]
        for a in additions:
            only = getattr(a, "stage", None)
            if only is not None and (owner is None or owner.current not in (only, UNSPLIT)):
                continue                                  # meant for the other stage of Two stages (or for a staged run only)
            if hasattr(a, "apply"):                 # a LoHa, LoKr or OFT: it works on the output itself
                out = a.apply(x, out, layer.bias) if getattr(a, "needs_bias", False) else a.apply(x, out)
                continue
            down, up = a.tensors(x if x.is_floating_point() else out)
            if getattr(a, "seq", None) is not None:             # only the rows the holder names; none named (no references this call): nothing to add
                start, end = a.seq.start, a.seq.end
                if start is None or end is None or x.dim() not in (2, 3):
                    continue
                dim = 0 if x.dim() == 2 else 1                  # H3 keeps its stream as [rows, features]; a batched model as [batch, rows, features]
                shift = getattr(ROWS, "offset", 0)              # a card that holds only a part of the sequence starts at this row
                start, end = max(start - shift, 0), min(end - shift, x.shape[dim])
                if end <= start:
                    continue
                h = torch.nn.functional.linear(torch.nn.functional.linear(x.narrow(dim, start, end - start).to(down.dtype), down), up).to(out.dtype)
                out = out.clone() if out.requires_grad else out
                target = out.narrow(dim, start, end - start)
                if a.rows is not None:                           # a LoRA of q, k or v alone on a fused q/k/v layer: its own columns only
                    target = target.narrow(-1, a.rows[0], a.rows[1])
                target.add_(h)
                continue
            xin = x.to(down.dtype)
            if conv:
                dims = down.dim() - 2
                fn = (torch.nn.functional.conv1d, torch.nn.functional.conv2d, torch.nn.functional.conv3d)[dims - 1]
                h = fn(xin, down, stride=layer.stride, padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
                h = fn(h, up)
            else:
                h = torch.nn.functional.linear(torch.nn.functional.linear(xin, down), up)
            h = h.to(out.dtype)
            if a.rows is None:
                out = out + h
            else:
                start, length = a.rows
                dim = 1 if conv else -1
                if out.requires_grad:
                    out = out.clone()
                out.narrow(dim, start, length).add_(h)
        return out
    hook.addition_of = (layer, additions, owner)        # what a copy of the layer on another card needs to carry the same additions
    return hook
