"""The cards a denoiser may spread one step over, and the copies of its blocks they hold.

`Cards(devices)` is set on the denoiser (`denoiser.cards = Cards([...])`). Its first device is the one the model already runs on;
every other device gets a full copy of the blocks the first time a step runs, kept until the weights change (a LoRA merge, a new
precision) and then made again. A step that cannot be split goes on one card as before, and the reason is said once in `notes`.
"""

import copy
import logging
import time
from typing import List, Optional

import torch

from . import parallel

log = logging.getLogger(__name__)
RESERVE_BYTES = 3 << 30                      # kept free on a card besides the blocks: its share of the step's own work


def _tensors(module):
    return [*module.parameters(), *module.buffers()]


def _bytes(module) -> int:
    seen, total = set(), 0
    for t in _tensors(module):
        if id(t) not in seen:
            seen.add(id(t))
            total += t.numel() * t.element_size()
    return total


def _fingerprint(blocks) -> tuple:
    """Where every weight is and how often it was written: the same value means the copies are still the same weights."""
    return tuple((t.data_ptr(), t._version) for t in _tensors(blocks))


def _why_not(blocks) -> Optional[str]:
    """A sentence when these blocks cannot be copied to other cards, else None."""
    main = parallel.device_of(blocks[0])
    for blk in blocks:
        for m in blk.modules():
            if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
                return "a hook sits on the blocks (an unmerged LoRA or a module that reads them), and it could not follow the weights to the other cards"
            if type(m).__name__.startswith("Lazy"):
                return "the weights are not converted yet"
        if any(t.device != main for t in _tensors(blk)):
            return "some blocks are away from the first card (offloaded), and a copy of them would not be the same weights"
    return None


class Cards:
    def __init__(self, devices):
        devices = [torch.device(d) for d in devices]
        if len(devices) < 2:
            raise ValueError("Cards needs at least two devices")
        self.devices: List[torch.device] = devices
        self.copies: List = []                # one ModuleList per extra device
        self.print = None                     # the fingerprint the copies were made from
        self.notes: List[str] = []
        self.said = set()
        self.off = False
        self.sink = None                      # where notes go (the job's notes); the ones said before it was set wait in `notes`
        self.sent = 0
        self.steps, self.seconds = 0, 0.0

    def say(self, text: str) -> None:
        if text not in self.said:
            self.said.add(text)
            self.notes.append(text)
            log.warning("%s", text)
            self.flush()

    def flush(self) -> None:
        if self.sink is not None:
            while self.sent < len(self.notes):
                self.sink(self.notes[self.sent])
                self.sent += 1

    # --- the copies -----------------------------------------------------------------------------

    def _make(self, blocks) -> bool:
        size = _bytes(blocks)
        for dev in self.devices[1:]:
            if dev.type == "cuda":
                free = torch.cuda.mem_get_info(dev)[0]
                if free < size + RESERVE_BYTES:
                    self.say(f"{dev} has {free / 2**30:.1f} GB free and the blocks are {size / 2**30:.1f} GB: the step stays on one card.")
                    return False
        began = time.perf_counter()
        made = []
        for dev in self.devices[1:]:
            out = torch.nn.ModuleList()
            for blk in blocks:
                twin = copy.deepcopy(blk)          # one block at a time, so the first card never holds more than a block extra
                twin.to(dev)
                out.append(twin)
            made.append(out)
        self.copies = made
        self.print = _fingerprint(blocks)
        self._speed()
        self.say(f"Copied the {len(blocks)} blocks ({size / 2**30:.1f} GB) to {len(self.devices) - 1} more card(s) in {time.perf_counter() - began:.1f} s.")
        return True

    def ready(self, blocks) -> bool:
        if self.off:
            return False
        reason = _why_not(blocks)
        if reason:
            self.say(f"This step runs on one card: {reason}.")
            return False
        if self.print == _fingerprint(blocks) and self.copies:
            return True
        self.copies, self.print = [], None
        for dev in self.devices[1:]:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        try:
            return self._make(blocks)
        except Exception as exc:                  # noqa: BLE001 -- a card out of memory or a weight type that cannot be copied costs speed, not the run
            self.copies, self.print = [], None
            self.off = True
            self.say(f"The other cards could not take the blocks ({type(exc).__name__}: {exc}): every step stays on one card.")
            return False

    def _speed(self) -> None:
        """The measured speed of a card-to-card copy, said once: the number to read when a rental is slower than expected."""
        a = self.devices[0]
        if a.type != "cuda":
            return
        size = 256 << 20
        for b in self.devices[1:]:
            src = torch.empty(size, dtype=torch.uint8, device=a)
            dst = torch.empty(size, dtype=torch.uint8, device=b)
            dst.copy_(src)                                       # the first copy sets the link up
            torch.cuda.synchronize(a), torch.cuda.synchronize(b)
            began = time.perf_counter()
            for _ in range(4):
                dst.copy_(src)
            torch.cuda.synchronize(a), torch.cuda.synchronize(b)
            gbs = 4 * size / (time.perf_counter() - began) / 1e9
            direct = torch.cuda.can_device_access_peer(a.index, b.index)
            self.say(f"{a} to {b}: {gbs:.0f} GB/s ({'direct' if direct else 'through host memory'}).")
            del src, dst

    # --- one step -------------------------------------------------------------------------------

    def run(self, model, h, t_emb, mod_segments, rope, attend, base_info, check):
        """The blocks over `h` on every card, or None when this step stays on one card."""
        if not self.ready(model.blocks):
            return None
        began = time.perf_counter()
        out = parallel.run_blocks([model.blocks, *self.copies], h, t_emb, mod_segments, rope, attend=attend, base_info=base_info,
                                  check=check, devices=self.devices)
        self.steps += 1
        self.seconds += time.perf_counter() - began
        return out
