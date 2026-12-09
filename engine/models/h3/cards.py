"""The cards a denoiser may spread one step over, and the blocks each of them holds.

`Cards(devices)` is set on the denoiser (`denoiser.cards = Cards([...])`). Its first device is the one the model already runs on.
Every other card gets the blocks it has room for, kept until the weights change (a LoRA merge, a new precision); the blocks it has
no room for visit it in turns on every step, from the one host copy the model already keeps (the same way the first card's offloaded
blocks visit it), so a card that cannot hold the model still takes part. A step that cannot be split goes on one card as before, and
the reason is said once in `notes`.
"""

import copy
import logging
import time
from typing import List, Optional

import torch

from . import parallel

log = logging.getLogger(__name__)
CODE = 8                                     # said in the set-up note, so a log shows which version of this code ran
RESERVE_BYTES = 3 << 30                      # kept free on a card besides its blocks: its share of the step's own work


def _tensors(module):
    return [*module.parameters(), *module.buffers()]


def _bytes(module) -> int:
    seen, total = set(), 0
    for t in _tensors(module):
        if id(t) not in seen:
            seen.add(id(t))
            total += t.numel() * t.element_size()
    return total


def _written(t) -> int:
    try:
        return t._version
    except RuntimeError:                      # a tensor made under inference mode keeps no count of its writes
        return -1


def _fingerprint(blocks) -> tuple:
    """Where every weight is, how often it was written, and how many merges have touched weights: the same value means the copies are
    still the same weights."""
    from backend.hooks import WEIGHTS
    return (WEIGHTS["epoch"], *((t.data_ptr(), _written(t)) for t in _tensors(blocks)))


def _own_hook(fn) -> bool:
    return getattr(fn, "__qualname__", "").startswith("Streamer.install")


def _ours(fn) -> bool:
    """A hook a copy must not inherit: the streamer's, and a weight addition's (which still points at the original layer)."""
    return _own_hook(fn) or getattr(fn, "addition_of", None) is not None


def _addition_hooks(module) -> list:
    return [h for h in module._forward_hooks.values() if getattr(h, "addition_of", None) is not None]


def _why_not(blocks) -> Optional[str]:
    """A sentence when these blocks cannot be copied to other cards, else None. The offload streamer's hooks are no reason, and
    neither are weight additions (a LoRA beside a layer): the copies get the same ones (see Cards.sync)."""
    for blk in blocks:
        for m in blk.modules():
            hooks = [*m._forward_hooks.values(), *m._forward_pre_hooks.values(), *m._backward_hooks.values()]
            if any(not _own_hook(h) and getattr(h, "addition_of", None) is None for h in hooks):
                return "a hook of a module sits on the blocks, and it could not follow the weights to the other cards"
            if type(m).__name__.startswith("Lazy"):
                return "the weights are not converted yet"
    return None


def _alias(blk):
    """A copy of the block's structure whose tensors are new objects over the same storage: moving the copy leaves the block alone."""
    memo = {}
    streamer = blk.__dict__.get("_streamer")
    if streamer is not None:
        memo[id(streamer)] = streamer                               # shared, not copied
    for t in _tensors(blk):
        memo[id(t)] = torch.nn.Parameter(t.data, requires_grad=False) if isinstance(t, torch.nn.Parameter) else t.detach()
    twin = copy.deepcopy(blk, memo)
    for m in twin.modules():
        for table in (m._forward_hooks, m._forward_pre_hooks, m._backward_hooks):
            for key in [k for k, h in table.items() if _ours(h)]:
                del table[key]
    twin.__dict__.pop("_streamer", None)
    for m in twin.modules():
        for name in ("_original", "_source"):                       # what a merge keeps to undo itself: a copy never undoes anything, and these are whole weights
            if m.__dict__.get(name) is not None:
                m.__dict__[name] = None
    return twin


def _named_card(exc) -> str:
    import re
    found = re.search(r"GPU (\d+) has a total capacity", str(exc))
    return f"cuda:{found.group(1)}" if found else ""


class Supply:
    """One card's blocks when some of them visit in turns: enter(i) brings block i to the card, leave(i) lets it go."""

    def __init__(self, blocks, device, resident):
        from backend.streaming import Streamer
        self.streamer = Streamer(blocks, device, resident, pin=False)
        self.streamed = set(self.streamer.streamed)

    def enter(self, i: int) -> None:
        if i in self.streamed:
            self.streamer._arrive(i)
            nxt = self.streamer._next_after(i)
            if nxt is not None:
                self.streamer._fetch(nxt)                           # the next one is copied while this one works

    def leave(self, i: int) -> None:
        if i in self.streamed:
            self.streamer._leave(i)


class Cards:
    def __init__(self, devices, budgets=None):
        devices = [torch.device(d) for d in devices]
        if len(devices) < 2:
            raise ValueError("Cards needs at least two devices")
        self.devices: List[torch.device] = devices
        self.slots = list(range(len(devices)))             # the cards this set-up uses: a card with no room for two blocks drops out
        self.budgets = budgets                # bytes each card may give its blocks (tests; None asks the card)
        self.copies: List = []                # one ModuleList per card (the first card's own list when it holds the blocks as they are)
        self.supplies: List = []              # per card None or a Supply
        self.print = None                     # the fingerprint the copies were made from
        self.hook_sig, self.hook_handles = None, []
        self.working = RESERVE_BYTES          # what a card needs besides its blocks for its share of a step (plan_for sets it from the job's size)
        self.planned = 0                      # the working room the copies were planned with
        self.verified = False                 # the first step of a process waits for every phase of every block, to name the place of a CUDA error
        self.hold_back = ""                    # a sentence when something in this job keeps the step on one card
        self.notes: List[str] = []
        self.said = set()
        self.off = False
        self.paused = False                   # a step of this job ran out of memory on the cards: the rest of the job stays on one card
        self.peak: List[int] = []             # the most each card held during a step of this job
        self.sink = None                      # where notes go (the job's notes); the ones said before it was set wait in `notes`
        self.sent = 0
        self.steps, self.seconds = 0, 0.0

    @property
    def active(self) -> List[torch.device]:
        return [self.devices[i] for i in self.slots]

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

    def plan_for(self, total_working: int) -> None:
        """The working memory a single card would need for this job's step (the estimate the memory manager uses). Each card here holds
        1/n of the tokens, and the traded q, k and v and their copies take about half as much again."""
        self.working = max(RESERVE_BYTES, int(total_working * 1.5 / len(self.devices)))
        self.paused, self.peak = False, []                  # a new job tries the cards again

    # --- the blocks on each card ----------------------------------------------------------------

    def _budget(self, rank) -> Optional[int]:
        dev = self.active[rank]
        if self.budgets is not None:
            return self.budgets[self.slots[rank]]
        if dev.type != "cuda":
            return None
        return torch.cuda.mem_get_info(dev)[0] - self.working

    def _make(self, blocks) -> bool:
        from backend.streaming import block_bytes, plan_resident
        began = time.perf_counter()
        sizes = [block_bytes(b) for b in blocks]
        streamer = next((b.__dict__["_streamer"] for b in blocks if "_streamer" in b.__dict__), None)
        away = set(streamer.streamed) if streamer is not None else set()            # offloaded on the first card
        lists, supplies, notes = [], [], []
        for rank, dev in enumerate(self.active):
            if rank == 0 and not away:
                lists.append(blocks)
                supplies.append(None)
                continue
            budget = self._budget(rank)
            if rank == 0:
                resident = [i for i in range(len(blocks)) if i not in away]
            elif budget is None or budget >= sum(sizes):
                resident = list(range(len(blocks)))
            else:
                if budget < 2 * max(sizes):
                    self.say(f"{dev} has room for {max(0, budget) / 2**30:.1f} GB of blocks and one block is {max(sizes) / 2**30:.1f} GB: it sits this job out.")
                    del self.slots[rank]
                    return len(self.slots) >= 2 and self._make(blocks)
                resident = plan_resident(sizes, budget)
            twins = torch.nn.ModuleList()
            for i, blk in enumerate(blocks):
                twin = _alias(blk)
                if rank != 0 and i in resident:
                    twin.to(dev)                                     # a real copy on the card
                twins.append(twin)
            for i in range(len(blocks)):
                if i not in resident and rank != 0:                  # a streamed block must wait on the host: a block that is on the first card is brought over
                    for t in _tensors(twins[i]):
                        if t.device.type != "cpu":
                            t.data = t.data.cpu()
            supply = Supply(twins, dev, resident) if len(resident) < len(blocks) else None
            lists.append(twins)
            supplies.append(supply)
            if supply is not None:
                notes.append(f"{dev}: {len(resident)} of {len(blocks)} blocks stay, {len(blocks) - len(resident)} visit in turns on every step")
        self.copies, self.supplies = lists, supplies
        self.planned = self.working
        self.print = _fingerprint(blocks)
        self._speed()
        for text in notes:
            self.say(text)
        self.say(f"Set up the {len(blocks)} blocks ({sum(sizes) / 2**30:.1f} GB) on {len(self.active)} cards in {time.perf_counter() - began:.1f} s (cards code {CODE}).")
        return True

    def _peaks(self) -> list:
        return [torch.cuda.max_memory_allocated(d) if d.type == "cuda" else 0 for d in self.active]

    def peaks(self) -> str:
        return ", ".join(f"{d} {p / 2**30:.1f} GB" for d, p in zip(self.active, self._peaks()))

    def ready(self, blocks) -> bool:
        if self.off or self.paused:
            return False
        if self.hold_back:
            self.say(f"This job runs on one card: {self.hold_back}.")
            return False
        reason = _why_not(blocks)
        if reason:
            self.say(f"This step runs on one card: {reason}.")
            return False
        if self.print == _fingerprint(blocks) and self.copies and self.working <= self.planned:
            return True
        self.copies, self.supplies, self.print = [], [], None
        self._forget_hooks()
        self.slots = list(range(len(self.devices)))
        for dev in self.devices[1:]:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        try:
            return self._make(blocks)
        except Exception as exc:                  # noqa: BLE001 -- a card out of memory or a weight type that cannot be copied costs speed, not the run
            self.copies, self.supplies, self.print = [], [], None
            self.off = True
            self.say(f"The other cards could not take the blocks ({type(exc).__name__}: {exc}): every step stays on one card.")
            return False

    def _forget_hooks(self) -> None:
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles, self.hook_sig = [], None

    def sync(self, blocks) -> None:
        """Gives the copies of the blocks the weight additions (LoRAs) the originals carry now. The additions belong to one job, the copies
        outlast it, so this runs every step and only works when the additions changed since the last step."""
        from backend.hooks import _make_hook
        wanted = {}
        for i, blk in enumerate(blocks):
            for path, m in blk.named_modules():
                for h in _addition_hooks(m):
                    wanted.setdefault((i, path), []).append(h.addition_of)
        sig = tuple((key, tuple((id(adds), len(adds), id(owner)) for _layer, adds, owner in items)) for key, items in sorted(wanted.items()))
        if sig == self.hook_sig:
            return
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []
        for rank, lst in enumerate(self.copies):
            if lst is blocks:
                continue                                      # the first card's own blocks carry them already
            for (i, path), items in wanted.items():
                twin = lst[i].get_submodule(path) if path else lst[i]
                for _layer, adds, owner in items:
                    self.hook_handles.append(twin.register_forward_hook(_make_hook(twin, adds, owner)))
        self.hook_sig = sig

    def _after_error(self, exc) -> None:
        """A step that failed leaves memory behind on every card (cached blocks of the allocator, buffers of the trade): give it back, and say
        how much each card has free, so the next job's loading is not starved and a report shows where the memory went."""
        import gc
        for supply in self.supplies:
            if supply is not None:
                for i in supply.streamed:                    # a block that was on its card when the step stopped goes back to its home copy
                    supply.streamer._leave(i)
        gc.collect()
        left = []
        for dev in self.active:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(dev)
                left.append(f"{dev} {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
        if left and exc is not None:
            self.say(f"A step on {len(self.active)} cards failed ({type(exc).__name__}); after it: " + ", ".join(left) + ".")

    def _speed(self) -> None:
        """The measured speed of a card-to-card copy, said once: the number to read when a rental is slower than expected."""
        a = self.active[0]
        if a.type != "cuda":
            return
        size = 256 << 20
        for b in self.active[1:]:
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
        self.sync(model.blocks)
        if not self.verified:
            for dev in self.active:                       # an error from the set-up (copies, the speed test) is named as such, not blamed on block 0
                if dev.type == "cuda":
                    try:
                        torch.cuda.synchronize(dev)
                    except Exception as exc:              # noqa: BLE001 -- re-raised with its place
                        raise RuntimeError(f"CUDA error while setting up the cards, on {dev}: {exc}") from exc
        began = time.perf_counter()
        for dev in self.active:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
        try:
            out = parallel.run_blocks(self.copies, h, t_emb, mod_segments, rope, attend=attend, base_info=base_info,
                                      check=check, devices=self.active, supplies=self.supplies, verify=0 if self.verified else len(model.blocks))
            self.verified = True
        except torch.OutOfMemoryError as exc:
            short = _named_card(exc) or "?"                   # handled below, once the error (and the step's tensors it keeps) is gone
        except BaseException as exc:
            self._after_error(exc)
            raise
        else:
            short = None
        if short is not None:
            peaks = self.peaks()
            self._after_error(None)
            self.paused = True                                # the rest of this job: one card, which has its own working room
            self.say(f"A step on {len(self.active)} cards ran out of memory on {short} (most held per card: {peaks}): "
                     f"this step and the rest of the job run on one card.")
            return None
        self.steps += 1
        self.peak = [max(a, b) for a, b in zip(self.peak, self._peaks())] if len(self.peak) == len(self.active) else self._peaks()
        self.seconds += time.perf_counter() - began
        return out
