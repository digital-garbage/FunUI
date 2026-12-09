"""Run a model whose blocks do not all fit on the GPU: the blocks that do not fit visit in turns.

The memory manager decides how many blocks stay on the compute device for the
whole run; the rest are "streamed": copied in just before they run and dropped
right after. The next streamed block is copied on a side stream while the
current one computes, so the copy hides behind the work.

Weights never travel back: the home copy of every streamed tensor is kept, and
"dropping" a block points its tensors at the home copy again. Nothing a block
computes can change its weights, so this is lossless and halves the traffic.
"""

from typing import Dict, List, Optional, Sequence

import torch


def _tensors(module: torch.nn.Module):
    for name, p in module.named_parameters(recurse=True):
        yield name, p
    for name, b in module.named_buffers(recurse=True):
        yield name, b


def block_bytes(module: torch.nn.Module) -> int:
    seen, total = set(), 0
    for _n, t in _tensors(module):
        if id(t) not in seen:
            seen.add(id(t))
            total += t.numel() * t.element_size()
    return total


class Streamer:
    def __init__(self, blocks: Sequence[torch.nn.Module], device: torch.device, resident: Sequence[int],
                 pin: bool = False):
        self.blocks = list(blocks)
        self.device = torch.device(device)
        self.resident = set(resident)
        self.streamed = [i for i in range(len(self.blocks)) if i not in self.resident]
        self.home: Dict[int, Dict[str, torch.Tensor]] = {}
        self.handles = []
        self.cuda = self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(self.device) if self.cuda else None
        self.ready: Dict[int, Optional[torch.cuda.Event]] = {}
        self.copies = 0                     # how many block copies were made (for reports and tests)
        for i in self.streamed:
            tensors = {}
            for name, t in _tensors(self.blocks[i]):
                data = t.data
                if pin and self.cuda and not data.is_pinned():
                    data = data.pin_memory()
                    t.data = data
                tensors[name] = data
            self.home[i] = tensors

    # --- moving -----------------------------------------------------------------------------------

    def _set(self, i: int, device_copy: bool) -> None:
        block = self.blocks[i]
        for name, t in _tensors(block):
            src = self.home[i][name]
            t.data = src.to(self.device, non_blocking=self.cuda, copy=True) if device_copy else src

    def _fetch(self, i: int) -> None:
        """Start copying block i onto the device (on the side stream when there is one)."""
        if i in self.ready:
            return
        self.copies += 1
        if self.cuda:
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.copy_stream):
                self._set(i, True)
                event = torch.cuda.Event()
                event.record(self.copy_stream)
            self.ready[i] = event
        else:
            self._set(i, True)
            self.ready[i] = None

    def _arrive(self, i: int) -> None:
        self._fetch(i)
        event = self.ready[i]
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
            for _n, t in _tensors(self.blocks[i]):
                t.data.record_stream(torch.cuda.current_stream(self.device))

    def _leave(self, i: int) -> None:
        self._set(i, False)
        self.ready.pop(i, None)

    def _next_after(self, i: int) -> Optional[int]:
        later = [j for j in self.streamed if j > i]
        return later[0] if later else (self.streamed[0] if self.streamed and self.streamed[0] != i else None)

    # --- hooks ------------------------------------------------------------------------------------

    def install(self) -> None:
        for i in self.streamed:
            block = self.blocks[i]

            def before(module, args, i=i):
                self._arrive(i)
                nxt = self._next_after(i)
                if nxt is not None:
                    self._fetch(nxt)            # copy ahead while this block computes

            def after(module, args, output, i=i):
                self._leave(i)

            self.handles.append(block.register_forward_pre_hook(before))
            self.handles.append(block.register_forward_hook(after))
            block._streamer = self                  # a caller that runs the block's parts itself (several cards) finds the way here

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        for block in self.blocks:
            block.__dict__.pop("_streamer", None)
        for i in list(self.ready):
            self._leave(i)
        for i in self.streamed:
            self._set(i, False)

    @property
    def streamed_bytes(self) -> int:
        return sum(block_bytes(self.blocks[i]) for i in self.streamed)


def plan_resident(block_sizes: List[int], budget: int, ahead: int = 1) -> List[int]:
    """Which blocks stay on the device, given the bytes left for blocks.

    Room is kept for `ahead` + 1 streamed blocks in flight (the one running and the one being
    copied). Blocks from the start stay first: they run first, so the copy of the rest can begin.
    """
    if sum(block_sizes) <= budget:
        return list(range(len(block_sizes)))
    flight = (ahead + 1) * max(block_sizes) if block_sizes else 0
    room = budget - flight
    keep, used = [], 0
    for i, size in enumerate(block_sizes):
        if used + size > room:
            break
        keep.append(i)
        used += size
    return keep
