"""The learned part of a LoRA run: low-rank pairs on chosen layers, the optimizer, the loss, and the files a run leaves.

Torch only, no model family: a family hands the trainer the layers to put pairs on (`targets`) and the blocks to recompute in
the backward pass (`checkpoint`); everything here works on any `torch.nn.Linear`-like layer.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

OPTIMIZERS = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "SGD": torch.optim.SGD, "RMSprop": torch.optim.RMSprop}
LOSSES = {"MSE": torch.nn.MSELoss, "L1": torch.nn.L1Loss, "Huber": torch.nn.HuberLoss, "SmoothL1": torch.nn.SmoothL1Loss}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
ID = re.compile(r"\A[0-9a-f]{12}\Z")


class Lora:
    """A low-rank pair per target layer, added to the layer's output by a forward hook: the layer, its weights and their casting stay as they are."""

    def __init__(self, targets, rank: int, alpha: float, dtype: torch.dtype, device, seed: int = 0):
        self.rank, self.alpha = int(rank), float(alpha)
        self.names = [name for name, _ in targets]
        self.pairs, self.handles = {}, []
        gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        for name, module in targets:
            inner, outer = int(module.in_features), int(module.out_features)
            down = torch.empty(self.rank, inner, dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(down, a=5 ** 0.5, generator=gen)
            down = torch.nn.Parameter(down.to(device=device, dtype=dtype))
            up = torch.nn.Parameter(torch.zeros(outer, self.rank, dtype=dtype, device=device))
            self.pairs[name] = (down, up)
            self.handles.append(module.register_forward_hook(self._hook(down, up)))

    def _hook(self, down, up):
        scale = self.alpha / self.rank
        linear = torch.nn.functional.linear

        def add(module, args, out):
            delta = linear(linear(args[0].to(down.dtype), down), up) * scale
            return out + delta.to(out.dtype)
        return add

    def parameters(self):
        return [p for pair in self.pairs.values() for p in pair]

    def count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def restore(self, saved) -> None:
        """Put a checkpoint's weights back; the layers must be the ones it was saved from."""
        if set(saved) != set(self.pairs):
            raise ValueError("the paused run was made for a different model or LoRA layout: start the training again")
        with torch.no_grad():
            for name, (down, up) in self.pairs.items():
                if saved[name][0].shape != down.shape or saved[name][1].shape != up.shape:
                    raise ValueError("the paused run used another rank: start the training again")
                down.copy_(saved[name][0])
                up.copy_(saved[name][1])

    def state(self, prefix: str = "diffusion_model.") -> dict:
        """The file's tensors, named the way a LoRA loader reads them (lora_down / lora_up / alpha per layer)."""
        out = {}
        for name, (down, up) in self.pairs.items():
            out[f"{prefix}{name}.lora_down.weight"] = down.detach().to("cpu").contiguous()
            out[f"{prefix}{name}.lora_up.weight"] = up.detach().to("cpu").contiguous()
            out[f"{prefix}{name}.alpha"] = torch.tensor(self.alpha)
        return out

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def checkpoint_hook(use_reentrant: bool = False):
    """A block hook (`hook(i, x, inner) -> y`) that drops the block's activations after the forward and recomputes them in the backward."""
    from torch.utils.checkpoint import checkpoint

    def hook(_i, x, inner):
        return checkpoint(inner, x, use_reentrant=use_reentrant)
    return hook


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


def save_checkpoint(folder: Path, run: str, lora: Lora, optimizer, step: int, loss: list, times: list, seconds: float) -> None:
    """Everything a resumed run needs besides the data: the LoRA, the optimizer's memory, the loss so far and where it stopped."""
    target = checkpoint_file(folder, run)
    part = target.with_name(target.name + ".part")                  # written aside and renamed: an interrupted save never cuts the one good copy short
    torch.save({"lora": {n: tuple(p.detach().cpu() for p in pair) for n, pair in lora.pairs.items()}, "optimizer": optimizer.state_dict(),
                "step": int(step), "loss": list(loss), "times": list(times), "seconds": float(seconds)}, part)
    part.replace(target)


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
        try:
            (Path(folder) / f"{run}.pt").unlink()
        except OSError:
            pass


def safe_stem(name: str) -> str:
    return "".join(c for c in str(name) if c.isalnum() or c in "-_ .").strip() or "funui_lora"


def save_lora(folder: Path, state: dict, name: str, meta: dict, replace: bool = False) -> str:
    """Into `folder` as <name>.safetensors, or <name>_2 and so on rather than over an earlier one. `replace`: take that name over (the preview)."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(name)
    n, path = 1, folder / f"{stem}.safetensors"
    while path.exists() and not replace:
        n += 1
        path = folder / f"{stem}_{n}.safetensors"
    tmp = path.with_suffix(".part")
    save_file(state, str(tmp), metadata={k: str(v) for k, v in meta.items()})
    tmp.replace(path)
    return path.name
