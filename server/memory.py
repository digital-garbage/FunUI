"""The memory manager: one referee for the compute device.

Every model part (denoiser, text encoder, VAE, ...) is registered here, and only
this file moves weights. A part asks to be on the compute device for a stretch of
work (`with memory.use(part):`); the manager makes room by moving the least
recently used parts back home, moves every parameter AND buffer of the part
(a buffer left behind is a device-mismatch crash under partial offload), and
measures what really happened instead of guessing with fixed factors.

Running out of memory is a job error with a plain sentence, never a crash: the
manager first frees every other part and tries once more.
"""

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch


class OutOfMemory(RuntimeError):
    """The compute device has no room for a part even with everything else moved out."""


def size_of(module: torch.nn.Module) -> int:
    seen = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += tensor.numel() * tensor.element_size()
    return total


def _move(module: torch.nn.Module, device: torch.device) -> None:
    module.to(device)
    for name, buf in module.named_buffers():          # buffers registered without persistence, and ones a .to() may skip
        if buf.device != device:
            raise RuntimeError(f"buffer {name} stayed on {buf.device} while moving to {device}")


@dataclass
class Part:
    name: str
    module: torch.nn.Module
    home: torch.device
    bytes: int
    on_device: bool = False
    last_used: float = 0.0
    users: int = 0


@dataclass
class Report:
    """What memory did during one job, for the job's result."""

    peak_device_bytes: int = 0
    load_seconds: float = 0.0
    offload_seconds: float = 0.0
    loads: List[str] = field(default_factory=list)
    offloads: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"peak_device_bytes": self.peak_device_bytes, "load_seconds": round(self.load_seconds, 3),
                "offload_seconds": round(self.offload_seconds, 3), "loads": list(self.loads), "offloads": list(self.offloads)}


def _free_bytes(device: torch.device) -> Optional[int]:
    if device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        return int(free)
    return None                                   # the CPU is home: nothing to make room for


class Memory:
    def __init__(self, device: str = "cpu", reserve_bytes: int = 1 << 30, home: str = "cpu"):
        self.device = torch.device(device)
        self.home = torch.device(home)
        self.reserve = reserve_bytes
        self.parts: Dict[str, Part] = {}
        self.report = Report()
        self._lock = threading.RLock()

    # --- parts ----------------------------------------------------------------------------------

    def register(self, name: str, module: torch.nn.Module) -> Part:
        with self._lock:
            if name in self.parts:
                raise ValueError(f"a part named {name} is already registered")
            module.to(self.home)
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)
            part = Part(name=name, module=module, home=self.home, bytes=size_of(module),
                        on_device=self.device == self.home)
            self.parts[name] = part
            return part

    def forget(self, name: str) -> None:
        with self._lock:
            part = self.parts.pop(name, None)
            if part is not None and part.users:
                self.parts[name] = part
                raise RuntimeError(f"{name} is still in use")

    # --- use ------------------------------------------------------------------------------------

    @contextlib.contextmanager
    def use(self, name: str):
        """The part's module, on the compute device for the duration of the block."""
        with self._lock:
            part = self.parts[name]
            self._bring(part)
            part.users += 1
        try:
            yield part.module
        finally:
            with self._lock:
                part.users -= 1
                part.last_used = time.monotonic()
                self._note_peak()

    def release(self, name: str) -> None:
        """Send a part home now (for example the denoiser before a large decode)."""
        with self._lock:
            part = self.parts[name]
            if part.users:
                raise RuntimeError(f"{name} is in use and cannot be moved out")
            self._send_home(part)

    def release_all(self, keep: tuple = ()) -> None:
        with self._lock:
            for part in self.parts.values():
                if part.name not in keep and not part.users:
                    self._send_home(part)

    def new_job(self) -> None:
        self.report = Report()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    # --- inside ---------------------------------------------------------------------------------

    def _bring(self, part: Part) -> None:
        if part.on_device:
            return
        self._make_room(part.bytes, keep=part.name)
        start = time.perf_counter()
        try:
            _move(part.module, self.device)
        except torch.OutOfMemoryError:
            _move(part.module, part.home)
            self.release_all(keep=(part.name,))
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                _move(part.module, self.device)
            except torch.OutOfMemoryError:
                _move(part.module, part.home)
                raise OutOfMemory(f"The {part.name} needs about {part.bytes / 2**30:.1f} GB on {self.device}, "
                                  f"and there is not that much free even with everything else moved out.") from None
        part.on_device = True
        self.report.load_seconds += time.perf_counter() - start
        self.report.loads.append(part.name)

    def _make_room(self, needed: int, keep: str) -> None:
        free = _free_bytes(self.device)
        if free is None:
            return
        for victim in sorted((p for p in self.parts.values() if p.on_device and not p.users and p.name != keep),
                             key=lambda p: p.last_used):
            if free - needed >= self.reserve:
                break
            self._send_home(victim)
            torch.cuda.empty_cache()
            free = _free_bytes(self.device)

    def _send_home(self, part: Part) -> None:
        if not part.on_device or part.home == self.device:
            return
        start = time.perf_counter()
        _move(part.module, part.home)
        part.on_device = False
        self.report.offload_seconds += time.perf_counter() - start
        self.report.offloads.append(part.name)

    def _note_peak(self) -> None:
        if self.device.type == "cuda":
            self.report.peak_device_bytes = max(self.report.peak_device_bytes,
                                                int(torch.cuda.max_memory_allocated(self.device)))
