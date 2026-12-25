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
import gc
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

log = logging.getLogger(__name__)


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


def _attr(module, path: str):
    for piece in path.split("."):
        module = getattr(module, piece)
    return module


def _move_direct_tensors(module: torch.nn.Module, device: torch.device) -> None:
    """Parameters and buffers that belong to the module itself, not to a child."""
    for name, p in list(module._parameters.items()):
        if p is not None and p.device != device:
            p.data = p.data.to(device)
    for name, b in list(module._buffers.items()):
        if b is not None and b.device != device:
            module._buffers[name] = b.to(device)


def _home_copies(module: torch.nn.Module) -> dict:
    """Every parameter and buffer as it sits at home, keyed by (module path, kind, name)."""
    out = {}
    for path, mod in module.named_modules():
        for name, p in mod._parameters.items():
            if p is not None:
                out[(path, "p", name)] = p.data
        for name, b in mod._buffers.items():
            if b is not None:
                out[(path, "b", name)] = b
    return out


def _restore_home(module: torch.nn.Module, home: dict) -> bool:
    """Point every tensor back at its home copy instead of copying it back from the device.

    Weights are never changed by a run, so this is lossless; and a weight read straight from its
    file stays file-backed (a copy back would put all of it in ordinary memory). False when the
    module's tensors no longer line up with what was kept (then a plain move is used)."""
    mods = dict(module.named_modules())
    plan = []
    for (path, kind, name), tensor in home.items():
        mod = mods.get(path)
        table = None if mod is None else (mod._parameters if kind == "p" else mod._buffers)
        if table is None or table.get(name) is None or table[name].shape != tensor.shape:
            return False
        plan.append((table, kind, name, tensor))
    for table, kind, name, tensor in plan:
        if kind == "p":
            table[name].data = tensor
        else:
            table[name] = tensor
    return True


def resolve_device(device) -> torch.device:
    """An indexed device: tensors report "cuda:0", so a bare "cuda" never compares equal to them."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _move_except(module: torch.nn.Module, path, device: torch.device) -> None:
    """Everything in `module` but the block list at `path` (a dotted path, split) goes to `device`."""
    for name, child in module.named_children():
        if name != path[0]:
            _move(child, device)
        elif len(path) > 1:
            _move_except(child, path[1:], device)
    _move_direct_tensors(module, device)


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
    stream: str = ""                 # attribute path of a list of blocks that may visit in turns ("blocks")
    working_bytes: int = 0           # room the part needs for its own work (activations), beyond its weights
    streamer: object = None          # set while the part runs with some blocks streamed
    home_tensors: dict = None        # the tensors as they sit at home, pointed back to on the way out
    may_settle: bool = True          # False while its weights are read straight from a packed file: the host holds no copy to save
    settled: bool = False            # the card is this part's home: it has no copy in host memory and leaves only when something else needs the room


@dataclass
class Report:
    """What memory did during one job, for the job's result."""

    peak_device_bytes: int = 0
    load_seconds: float = 0.0
    offload_seconds: float = 0.0
    loads: List[str] = field(default_factory=list)
    offloads: List[str] = field(default_factory=list)
    streamed: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"peak_device_bytes": self.peak_device_bytes, "load_seconds": round(self.load_seconds, 3),
                "offload_seconds": round(self.offload_seconds, 3), "loads": list(self.loads), "offloads": list(self.offloads),
                "streamed": list(self.streamed)}


def _free_bytes(device: torch.device) -> Optional[int]:
    if device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        return int(free)
    return None                                   # the CPU is home: nothing to make room for


class Memory:
    def __init__(self, device: str = "cpu", reserve_bytes: int = 1 << 30, home: str = "cpu",
                 free_bytes=None, force_moves: bool = False):
        """`free_bytes(device)` and `force_moves` exist for tests: they let the CPU stand in for a small GPU."""
        self.free_bytes = free_bytes or _free_bytes
        self.force_moves = force_moves
        self.device = resolve_device(device)
        self.home = resolve_device(home)
        self.reserve = reserve_bytes
        self.settle_headroom: Optional[int] = None              # set by the server: card room left for the work of other parts when one settles
        self.parts: Dict[str, Part] = {}
        self.report = Report()
        self._lock = threading.RLock()
        self.killers = []                        # callables that end whatever holds card memory outside the parts (the enhancer's server), busy or not: asked after an out-of-memory
        self.yielders = []                       # callables that give back card memory held outside the parts (the enhancer's model); each returns whether it freed anything

    # --- parts ----------------------------------------------------------------------------------

    def add_yielder(self, fn) -> None:
        """`fn()` frees card memory this manager does not own, if it can do so right now (not while it is busy). Asked when a part would otherwise not fit."""
        self.yielders.append(fn)

    def add_killer(self, fn) -> None:
        """`fn()` ends the holder even if it is busy, and returns whether it freed anything. Used only after an out-of-memory."""
        self.killers.append(fn)

    def kill(self) -> bool:
        """The first step after an out-of-memory: end the enhancer (the cheapest big memory to give back), then free the cache."""
        freed = False
        for fn in list(self.killers):
            try:
                freed = bool(fn()) or freed
            except Exception:                    # noqa: BLE001
                continue
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return freed

    def _yield(self) -> bool:
        freed = False
        for fn in list(self.yielders):
            try:
                freed = bool(fn()) or freed
            except Exception:                    # noqa: BLE001 -- a holder that cannot let go does not stop the others
                continue
        if freed and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return freed

    def _free_for(self, needed: int) -> Optional[int]:
        """The free room on the card. What PyTorch only keeps for later use counts as free: it is given back before anything has to move."""
        free = self.free_bytes(self.device)
        if free is not None and free - needed < self.reserve and self.device.type == "cuda":
            torch.cuda.empty_cache()
            free = self.free_bytes(self.device)
            if free - needed < self.reserve:                 # what finished runs left tied up in loops of references goes too: a moment here, a minute or more for a model that would have to move
                gc.collect()
                torch.cuda.empty_cache()
                free = self.free_bytes(self.device)
        return free

    @staticmethod
    def _to_move(parts, short: int):
        """Which settled part goes when `short` bytes are missing: the smallest that is enough alone, else the largest."""
        enough = [p for p in parts if p.bytes >= short]
        return min(enough, key=lambda p: (p.bytes, p.last_used)) if enough else max(parts, key=lambda p: p.bytes)

    def _room_for(self, needed: int, keep: str = "") -> None:
        """After the parts have gone home, whoever else holds the card gives way when `needed` still does not fit."""
        free = self._free_for(needed)
        if free is not None and free - needed < self.reserve and self.yielders:
            self._yield()
            free = self.free_bytes(self.device)
        if free is not None and free - needed < self.reserve:
            self.unsettle_idle(needed, keep)               # what is not working right now gives the card back: the work comes first

    def register(self, name: str, module: torch.nn.Module, stream: str = "", working_bytes: int = 0) -> Part:
        with self._lock:
            if name in self.parts:
                raise ValueError(f"a part named {name} is already registered")
            module.to(self.home)
            module.eval()
            home_copies = _home_copies(module)
            for p in module.parameters():
                p.requires_grad_(False)
            try:
                blocks = _attr(module, stream) if stream else None
            except AttributeError:
                blocks = None
            if stream and not isinstance(blocks, torch.nn.ModuleList):
                raise ValueError(f"{name}.{stream} is not a list of blocks in the part")
            part = Part(name=name, module=module, home=self.home, bytes=size_of(module),
                        on_device=self.device == self.home and not self.force_moves, stream=stream,
                        working_bytes=working_bytes)
            part.home_tensors = home_copies
            self.parts[name] = part
            return part

    def forget(self, name: str) -> None:
        with self._lock:
            part = self.parts.pop(name, None)
            if part is not None and part.users:
                self.parts[name] = part
                raise RuntimeError(f"{name} is still in use")

    def discard(self, name: str) -> None:
        """Let go of a part for good, wherever its weights are now: its streaming hooks come off and nothing is copied home first."""
        with self._lock:
            part = self.parts.get(name)
            if part is None:
                return
            if part.users:
                raise RuntimeError(f"{name} is still in use")
            if part.streamer is not None:
                part.streamer.remove()
                part.streamer = None
            self.parts.pop(name, None)
            part.module = None
            part.home_tensors = None

    # --- use ------------------------------------------------------------------------------------

    @contextlib.contextmanager
    def use(self, name: str, working_bytes: Optional[int] = None, stay=()):
        """The part's module, on the compute device for the duration of the block, but for the pieces of it in `stay`, which wait at home (the
        caller brings them over when it needs them, and calls `take_back` in the end). `working_bytes` is the room
        this use needs beyond the weights (activations); it sets how much of the part may stay resident."""
        with self._lock:
            part = self.parts[name]
            if working_bytes is not None and working_bytes != part.working_bytes:
                if part.on_device and not part.users and self._short(part, working_bytes):
                    self._send_home(part)                # re-plan with the new working room
                part.working_bytes = working_bytes
            self._bring(part, stay)
            self._room_for(part.working_bytes, part.name)          # the weights are in: the working room for this use must fit too
            part.users += 1
        try:
            yield part.module
        finally:
            with self._lock:
                part.users -= 1
                part.last_used = time.monotonic()
                self._note_peak()
                if not part.users and part.on_device and part.may_settle and not part.settled and part.streamer is None and self.settle_headroom is not None \
                        and self.can_settle(part.name, part.bytes, self.settle_headroom, part.working_bytes):
                    self.settle(part.name)                 # it fits on the card beside the others: no host copy is kept

    def release(self, name: str) -> None:
        """Send a part home now (for example the denoiser before a large decode)."""
        with self._lock:
            part = self.parts[name]
            if part.users:
                raise RuntimeError(f"{name} is in use and cannot be moved out")
            self._send_home(part)

    def take_back(self, module: torch.nn.Module) -> None:
        """A run moved some of this part's tensors on its own: all of it goes home, so that where it is and where it is said to be agree again."""
        with self._lock:
            part = next(p for p in self.parts.values() if p.module is module)
            if part.settled:
                self.unsettle(part)
            else:
                self._send_home(part, force=True)

    def free_for_outside(self, needed: int) -> None:
        """`needed` bytes of the card for a language model, which is loaded outside the manager: idle parts go home, then as many settled ones as it takes."""
        self.release_all()
        with self._lock:
            self.room_for_outside(needed)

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

    def _short(self, part: Part, working_bytes: int) -> bool:
        free = self._free_for(working_bytes - part.working_bytes)
        return free is not None and free - self.reserve < working_bytes - part.working_bytes

    def _bring(self, part: Part, stay=()) -> None:
        if part.on_device:
            for piece in stay:
                _move(piece, part.home)
            return
        start = time.perf_counter()
        need = part.bytes - sum(size_of(piece) for piece in stay) + part.working_bytes
        self._make_room(need, keep=part.name)
        self._room_for(need, part.name)
        free = self.free_bytes(self.device)
        if part.stream and free is not None and free - self.reserve < part.bytes + part.working_bytes:
            self._bring_partial(part, free)
        elif stay:
            self._bring_without(part, stay)
        else:
            self._bring_full(part)
        part.on_device = True
        self.report.load_seconds += time.perf_counter() - start
        self.report.loads.append(part.name)

    def _bring_full(self, part: Part) -> None:
        try:
            _move(part.module, self.device)
        except torch.OutOfMemoryError:
            _move(part.module, part.home)
            self.release_all(keep=(part.name,))
            for other in list(self.parts.values()):
                if other.settled and not other.users and other.name != part.name:
                    self.unsettle(other)
            self.kill()
            self._yield()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                _move(part.module, self.device)
            except torch.OutOfMemoryError:
                _move(part.module, part.home)
                raise OutOfMemory(f"The {part.name} needs about {part.bytes / 2**30:.1f} GB on {self.device}, "
                                  f"and there is not that much free even with everything else moved out.") from None

    def _bring_without(self, part: Part, stay) -> None:
        """Everything but the pieces in `stay` goes over."""
        waiting = {id(piece) for piece in stay}

        def walk(module):
            for child in module.children():
                if id(child) in waiting:
                    continue
                if any(id(inner) in waiting for inner in child.modules()):
                    walk(child)
                else:
                    _move(child, self.device)
            _move_direct_tensors(module, self.device)
        try:
            walk(part.module)
        except torch.OutOfMemoryError:
            _move(part.module, part.home)
            raise OutOfMemory(f"The {part.name} needs about {(part.bytes - sum(size_of(p) for p in stay)) / 2**30:.1f} GB on {self.device} with "
                              f"{len(stay)} block(s) kept in system memory, and there is not that much free.") from None

    def _bring_partial(self, part: Part, free: int) -> None:
        """Everything but the blocks goes over; then as many blocks as fit stay, and the rest visit in turns."""
        from .streaming import Streamer, block_bytes, plan_resident
        blocks = _attr(part.module, part.stream)
        sizes = [block_bytes(b) for b in blocks]
        rest = part.bytes - sum(sizes)
        budget = free - self.reserve - part.working_bytes - rest
        if budget < 2 * max(sizes, default=0):
            raise OutOfMemory(f"The {part.name} cannot run on {self.device}: even streaming its blocks one by one "
                              f"needs about {(rest + 2 * max(sizes) + part.working_bytes) / 2**30:.1f} GB free.")
        resident = plan_resident(sizes, budget)
        try:
            _move_except(part.module, part.stream.split("."), self.device)
            for i in resident:
                _move(blocks[i], self.device)
            streamer = Streamer(blocks, self.device, resident)
            streamer.install()
            part.streamer = streamer
        except torch.OutOfMemoryError:
            self._send_home(part, force=True)
            raise OutOfMemory(f"The {part.name} ran out of room on {self.device} while loading.") from None
        self.report.streamed.append(f"{part.name}: {len(blocks) - len(resident)} of {len(blocks)} blocks visit in turns")

    def can_settle(self, name: str, need_bytes: int, headroom_bytes: int = 0, working_bytes: int = 0) -> bool:
        """Whether the card can be this part's home: its finished size, its working room and `headroom_bytes` for the other parts' work fit
        on the whole card beside what other parts keep there. Only a CUDA card is home to a part."""
        with self._lock:
            part = self.parts[name]
            if self.device.type != "cuda" or part.users or part.streamer is not None:
                return False
            try:
                total = int(self._total_bytes(self.device))
            except Exception:                    # noqa: BLE001 -- the size of the card unknown: not settled
                return False
            kept = sum(p.bytes for p in self.parts.values() if p is not part and p.on_device and (p.users or not p.settled))      # a settled part gives way when the room is needed
            return need_bytes + max(part.working_bytes, working_bytes) + headroom_bytes + self.reserve + kept <= total

    def settle(self, name: str) -> None:
        """The card becomes the part's home: everything moves over and no host copy stays. `_make_room` gives it back to the host only when
        another part needs the room."""
        with self._lock:
            part = self.parts[name]
            if self.device.type == "cuda" and not part.on_device:
                self._room_for(part.bytes, name)              # others that are idle give the card back first
            _move(part.module, self.device)
            part.home, part.on_device, part.settled = self.device, True, True
            part.home_tensors, part.bytes = _home_copies(part.module), size_of(part.module)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def unsettle(self, part: Part) -> None:
        """A settled part goes back to the host, so the card has the room."""
        began = time.perf_counter()
        _move(part.module, self.home)
        for m in part.module.modules():
            m.__dict__.pop("store_on", None)               # a layer rebuilt from now on is kept in the host again
        part.home, part.on_device, part.settled = self.home, False, False
        part.home_tensors = _home_copies(part.module)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        log.info("%s moved to host memory to make room on the card: %.0f GB in %.0f s", part.name, part.bytes / 2**30, time.perf_counter() - began)

    def unsettle_idle(self, needed: int = 0, keep: str = "") -> bool:
        """Settled parts that nobody is using go back to the host, as little as is enough, until `needed` bytes (and the reserve) are
        free. needed=0 with no limit lets every one of them go. -> whether a part was moved."""
        moved = False
        free = self._free_for(needed) if needed else self.free_bytes(self.device)
        while idle := [p for p in self.parts.values() if p.settled and not p.users and p.name != keep]:
            if needed and free is not None and free - needed >= self.reserve:
                break
            self.unsettle(self._to_move(idle, needed + self.reserve - free if needed and free is not None else 0))
            moved = True
            free = self.free_bytes(self.device)
        return moved

    def room_for_outside(self, needed: int) -> None:
        """Someone outside the manager (a clip tool) needs `needed` bytes of the card: settled parts go back to the host, as little as is enough,
        only while the room is still short."""
        free = self._free_for(needed)
        while free is not None and free - self.reserve < needed and (idle := [p for p in self.parts.values() if p.settled and not p.users]):
            self.unsettle(self._to_move(idle, needed + self.reserve - free))
            free = self.free_bytes(self.device)

    def _total_bytes(self, device: torch.device) -> int:
        return torch.cuda.get_device_properties(device).total_memory

    def _make_room(self, needed: int, keep: str) -> None:
        free = self._free_for(needed)
        if free is None:
            return
        idle = [p for p in self.parts.values() if p.on_device and not p.users and p.name != keep]
        for victim in sorted((p for p in idle if not p.settled), key=lambda p: p.last_used):
            if free - needed >= self.reserve:
                return
            self._send_home(victim)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            free = self.free_bytes(self.device)
        # The only copy of a settled part is on the card, so moving it takes long. The enhancer goes first.
        if free - needed < self.reserve and any(p.settled for p in idle):
            self._yield()
            self.unsettle_idle(needed, keep)

    def _send_home(self, part: Part, force: bool = False) -> None:
        if not force and (not part.on_device or (part.home == self.device and not self.force_moves)):
            return
        start = time.perf_counter()
        if part.streamer is not None:
            part.streamer.remove()
            part.streamer = None
        if not (part.home_tensors and _restore_home(part.module, part.home_tensors)):
            _move(part.module, part.home)
        part.on_device = False
        self.report.offload_seconds += time.perf_counter() - start
        self.report.offloads.append(part.name)

    def _note_peak(self) -> None:
        if self.device.type == "cuda":
            self.report.peak_device_bytes = max(self.report.peak_device_bytes,
                                                int(torch.cuda.max_memory_allocated(self.device)))
