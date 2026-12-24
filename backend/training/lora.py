"""The learned part of a LoRA run: low-rank pairs on chosen layers, the optimizer, the loss, and the files a run leaves.

Torch only, no model family: a family hands the trainer the layers to put pairs on (`targets`) and the blocks to recompute in
the backward pass (`checkpoint`); everything here works on any `torch.nn.Linear`-like layer.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import torch

OPTIMIZERS = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "SGD": torch.optim.SGD, "RMSprop": torch.optim.RMSprop}
LOSSES = {"MSE": torch.nn.MSELoss, "L1": torch.nn.L1Loss, "Huber": torch.nn.HuberLoss, "SmoothL1": torch.nn.SmoothL1Loss}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
ID = re.compile(r"\A[0-9a-f]{12}\Z")


class Adapter:
    """What every trained adapter kind shares: one tuple of trainable tensors per target layer, kept in `pairs`, a forward hook per layer that
    applies them (the layer, its weights and their casting stay as they are), and the file's names for them."""

    algorithm = ""
    keys = ()                                  # the file's suffix for each tensor of a tuple, in order

    def __init__(self, targets, rank: int, alpha: float, dtype: torch.dtype, device, seed: int = 0):
        self.rank, self.alpha = int(rank), float(alpha)
        self.names = [name for name, _ in targets]
        self.pairs, self.handles = {}, []
        gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        try:
            for name, module in targets:
                made = self.make(module, dtype, device, gen)
                params = tuple(torch.nn.Parameter(t.to(device=device, dtype=dtype)) for t in made)
                self.pairs[name] = params
                self.handles.append(module.register_forward_hook(self.hook(module, params)))
        except BaseException:
            for h in self.handles:                          # a layer failed: the ones before it must not stay hooked on the shared model
                h.remove()
            raise

    def parameters(self):
        return [p for pair in self.pairs.values() for p in pair]

    def count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def restore(self, saved) -> None:
        """Put a checkpoint's weights back; the layers must be the ones it was saved from."""
        if set(saved) != set(self.pairs):
            raise ValueError("the paused run was made for a different model or adapter layout: start the training again")
        with torch.no_grad():
            for name, params in self.pairs.items():
                if len(saved[name]) != len(params) or any(a.shape != b.shape for a, b in zip(saved[name], params)):
                    raise ValueError("the paused run used another rank or algorithm: start the training again")
                for a, b in zip(saved[name], params):
                    b.copy_(a)

    def state(self, prefix: str = "diffusion_model.") -> dict:
        """The file's tensors, named the way a loader reads them."""
        out = {}
        for name, params in self.pairs.items():
            for key, p in zip(self.keys, params):
                out[f"{prefix}{name}.{key}"] = p.detach().to("cpu").contiguous()
            out[f"{prefix}{name}.alpha"] = torch.tensor(self.alpha)
        return out

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


class Lora(Adapter):
    """A low-rank pair per target layer, added to the layer's output."""

    algorithm = "LoRA"
    keys = ("lora_down.weight", "lora_up.weight")

    def make(self, module, dtype, device, gen):
        down = torch.empty(self.rank, int(module.in_features), dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(down, a=5 ** 0.5, generator=gen)
        return down, torch.zeros(int(module.out_features), self.rank)

    def hook(self, module, params):
        down, up = params
        scale = self.alpha / self.rank
        linear = torch.nn.functional.linear

        def add(_module, args, out):
            delta = linear(linear(args[0].to(down.dtype), down), up) * scale
            return out + delta.to(out.dtype)
        return add


class LoHa(Adapter):
    """Two low-rank products multiplied elementwise: a weight change of the layer's full shape from far fewer values."""

    algorithm = "LoHa"
    keys = ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")

    def make(self, module, dtype, device, gen):
        out, inn = int(module.out_features), int(module.in_features)
        r = self.rank
        return (torch.randn(out, r, generator=gen) * 0.1, torch.zeros(r, inn), torch.randn(out, r, generator=gen) * 0.1,
                torch.randn(r, inn, generator=gen) * 0.01)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.alpha = float(self.rank)             # the file's scale alpha / rank is 1: the trained values are the change itself

    def hook(self, module, params):
        from backend.adapters import loha_weight

        def add(_module, args, out):
            w = loha_weight(*params).to(out.dtype)
            return out + torch.nn.functional.linear(args[0].to(out.dtype), w)
        return add


class LoKr(Adapter):
    """The Kronecker product of a small matrix and another: a weight change of the layer's full shape."""

    algorithm = "LoKr"
    keys = ("lokr_w1", "lokr_w2")

    def make(self, module, dtype, device, gen):
        from backend.adapters import factorization
        out_l, out_k = factorization(int(module.out_features), self.rank)
        in_m, in_n = factorization(int(module.in_features), self.rank)
        w2 = torch.empty(out_k, in_n, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(w2, a=5 ** 0.5, generator=gen)
        return torch.zeros(out_l, in_m), w2

    def hook(self, module, params):
        from backend.adapters import lokr_weight

        def add(_module, args, out):
            w = lokr_weight(*params).to(out.dtype)
            return out + torch.nn.functional.linear(args[0].to(out.dtype), w)
        return add


class OFT(Adapter):
    """Orthogonal blocks that turn the layer's output channels, starting from no turn at all."""

    algorithm = "OFT"
    keys = ("oft_blocks",)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.alpha = 0.0                           # in an OFT file alpha is a limit on the turn; 0 means none

    def make(self, module, dtype, device, gen):
        from backend.adapters import factorization
        size, count = factorization(int(module.out_features), self.rank)
        return (torch.zeros(count, size, size),)

    def hook(self, module, params):
        from backend.adapters import oft_matrix, oft_rotate

        def turn(_module, args, out):
            return oft_rotate(out, oft_matrix(params[0]), getattr(module, "bias", None))
        return turn


ALGORITHMS = {cls.algorithm: cls for cls in (Lora, LoHa, LoKr, OFT)}


def make(algorithm: str, targets, rank: int, alpha: float, dtype, device, seed: int = 0) -> Adapter:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"The algorithm is one of {', '.join(ALGORITHMS)}, not {algorithm!r}.")
    return ALGORITHMS[algorithm](targets, rank, alpha, dtype, device, seed)


def checkpoint_hook(use_reentrant: bool = False):
    """A block hook (`hook(i, x, inner) -> y`) that drops the block's activations after the forward and recomputes them in the backward."""
    from torch.utils.checkpoint import checkpoint

    def hook(_i, x, inner):
        return checkpoint(inner, x, use_reentrant=use_reentrant)
    return hook


def swap_hook(blocks, count: int, device, checkpointed: bool = True):
    """A block hook (`hook(i, x, inner) -> y`) that keeps the first `count` blocks in system memory: one is moved to `device` for its own
    forward (and for its recomputation in the backward pass) and back right after. With `checkpointed` the block's activations are dropped
    as well. Returns (the hook, the indices kept in system memory); the caller moves those blocks off the card first."""
    from torch.utils.checkpoint import checkpoint
    held = set(range(min(max(0, int(count)), len(blocks))))

    def hook(i, x, inner):
        if i in held:
            block = blocks[i]

            def run(y):
                block.to(device)
                try:
                    return inner(y)
                finally:
                    block.to("cpu")
        else:
            run = inner
        return checkpoint(run, x, use_reentrant=False) if checkpointed else run(x)
    return hook, held


MADE_WITH = ("algorithm", "rank", "optimizer")           # the settings a saved state belongs to


def carry_on(optimizer, resume: dict, name: str, lr: float) -> bool:
    """Give the optimizer its memory of a paused run back; the learning rate stays the one asked for now. False when the state is of another
    kind of optimizer: this one starts without a memory."""
    saved = resume["optimizer"]
    was = (resume.get("made") or {}).get("optimizer")
    if was != name if was else set(saved["param_groups"][0]) != set(optimizer.state_dict()["param_groups"][0]):
        return False
    optimizer.load_state_dict(saved)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return True


def optimizer_for(name: str, params, lr: float):
    if name not in OPTIMIZERS:
        raise ValueError(f"The optimizer is one of {', '.join(OPTIMIZERS)}, not {name!r}.")
    return OPTIMIZERS[name](params, lr=lr)


def loss_for(name: str):
    if name not in LOSSES:
        raise ValueError(f"The loss is one of {', '.join(LOSSES)}, not {name!r}.")
    return LOSSES[name]()


# --- what a paused run leaves on disk
def checkpoint_file(folder: Path, run: str) -> Path:
    if not ID.fullmatch(str(run)):
        raise ValueError("that is not the name of a paused run")
    Path(folder).mkdir(parents=True, exist_ok=True)
    return Path(folder) / f"{run}.pt"


def save_checkpoint(folder: Path, run: str, lora: Lora, optimizer, step: int, loss: list, times: list, seconds: float, made: dict | None = None) -> None:
    """Everything a resumed run needs besides the data: the LoRA, the optimizer's memory, the loss so far and where it stopped."""
    target = checkpoint_file(folder, run)
    part = target.with_name(target.name + ".part")                  # written aside and renamed: an interrupted save never cuts the one good copy short
    try:
        torch.save({"lora": {n: tuple(p.detach().cpu() for p in pair) for n, pair in lora.pairs.items()}, "optimizer": optimizer.state_dict(),
                    "step": int(step), "loss": list(loss), "times": list(times), "seconds": float(seconds), "made": dict(made or {})}, part)
        part.replace(target)
    except BaseException:                                           # a full disk: half a state helps nobody and keeps it full
        part.unlink(missing_ok=True)
        raise


def load_checkpoint(folder: Path, run: str) -> dict:
    """The saved state of a paused run, or a ValueError saying why it cannot be carried on."""
    path = checkpoint_file(folder, run)
    if not path.is_file():
        raise ValueError("the paused run's saved state is gone: start the training again")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:                                         # a file cut short by an interrupted save
        raise ValueError(f"the paused run's saved state could not be read ({exc}): start the training again") from exc


def has_checkpoint(folder: Path, run) -> bool:
    return bool(ID.fullmatch(str(run))) and (Path(folder) / f"{run}.pt").is_file()


def forget_checkpoint(folder: Path, run) -> None:
    if ID.fullmatch(str(run)):
        for name in (f"{run}.pt", f"{run}.pt.part"):                 # the second one is of a server that was cut off while it saved
            with contextlib.suppress(OSError):
                (Path(folder) / name).unlink()


def safe_stem(name: str) -> str:
    return "".join(c for c in str(name) if c.isalnum() or c in "-_ .").strip() or "funui_lora"


def _written_in(path: Path) -> dict | None:
    """What is written inside a LoRA file about itself, or None when it cannot be read."""
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework="pt") as f:
            return f.metadata() or {}
    except Exception:                                                # noqa: BLE001 -- not a readable file, so not one of ours
        return None


def previews_of(folder: Path, run: str) -> list:
    """The preview files that run left in the loras folder. They are known by what is written inside: a file that is only named like one is
    somebody's own."""
    try:
        named = sorted(p for p in Path(folder).iterdir() if "_preview" in p.name and p.suffix == ".safetensors")
    except OSError:
        return []
    return [p for p in named if run and (_written_in(p) or {}).get("preview_of") == run]


def copies_of(folder: Path, run: str, stem: str) -> dict:
    """The copies that run saved along the way and its preview -> {file name: step, or None for a preview}. A file says itself which run made it,
    whatever the LoRA is called by now; one from before files did is known by its name."""
    named = re.compile(r"(.+)_(?:step(\d+)|preview)(_\d+)?\.safetensors")
    out = {}
    try:
        found = [(p, m) for p in Path(folder).iterdir() if (m := named.fullmatch(p.name)) and p.is_file()]
    except OSError:
        return {}
    for path, m in found:
        said = _written_in(path) or {}
        by = said.get("run") or said.get("preview_of")
        if by == run if by else m[1] == stem:
            out[path.name] = int(m[2]) if m[2] else None
    return out


def save_lora(folder: Path, state: dict, name: str, meta: dict, over: Path | None = None) -> str:
    """Into `folder` as <name>.safetensors, or <name>_2 and so on rather than over an earlier one. `over`: replace that file instead."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(name)
    n, path = 1, folder / f"{stem}.safetensors"
    while path.exists():
        n += 1
        path = folder / f"{stem}_{n}.safetensors"
    path = over or path
    tmp = path.with_suffix(".part")
    save_file(state, str(tmp), metadata={k: str(v) for k, v in meta.items()})
    tmp.replace(path)
    return path.name
