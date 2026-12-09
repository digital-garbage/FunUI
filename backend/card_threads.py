"""Kernel calls that must run on a thread of their own card.

comfy-kitchen keeps its cuBLASLt handle (and the matmul plans made with it) per thread, not per card: the first call in a thread
makes the handle on the card that is current then, and every later call in that thread uses it, whatever card its tensors are on.
A cuBLAS handle belongs to one card, so a thread that drives several cards (one job spread over all cards) would hand the second
card a handle of the first: an illegal memory access.

`on_its_card(fn)` wraps such a call: a thread keeps the card of its first call as its own, and a call on any other card is handed
to a long-lived launcher thread of that card (which only ever calls on that card, so its handle is made there). The launcher only
queues the kernels, on the caller's stream, under the caller's grad and inference modes, and the caller waits for that, not for the
kernels: the cards still compute at the same time. One card never pays anything.
"""

import queue
import threading
from typing import Dict, Optional

import torch

_HOMES: Dict[int, int] = {}                 # thread id -> index of the card that thread's kernel library state belongs to
_LAUNCHERS: Dict[int, "_Launcher"] = {}
_LOCK = threading.Lock()


def _card_of(args, kwargs) -> Optional[int]:
    for v in (*args, *kwargs.values()):
        if torch.is_tensor(v) and v.device.type == "cuda":
            return v.device.index if v.device.index is not None else torch.cuda.current_device()
    return None


class _Launcher:
    def __init__(self, index: int):
        self.index = index
        self.jobs: "queue.Queue" = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name=f"funui-card-{index}", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.set_device(self.index)
        _HOMES[threading.get_ident()] = self.index
        while True:
            fn, args, kwargs, stream, grad, inference, box, done = self.jobs.get()
            try:
                with torch.cuda.stream(stream), torch.inference_mode(inference), torch.set_grad_enabled(grad):
                    box.append((True, fn(*args, **kwargs)))
            except BaseException as exc:            # noqa: BLE001 -- handed back to the caller
                box.append((False, exc))
            finally:
                done.set()

    def call(self, fn, args, kwargs):
        box, done = [], threading.Event()
        stream = torch.cuda.current_stream(self.index) if torch.cuda.is_available() else None
        self.jobs.put((fn, args, kwargs, stream, torch.is_grad_enabled(), torch.is_inference_mode_enabled(), box, done))
        done.wait()
        ok, value = box[0]
        if ok:
            return value
        raise value


def _launcher(index: int) -> _Launcher:
    with _LOCK:
        got = _LAUNCHERS.get(index)
        if got is None:
            got = _LAUNCHERS[index] = _Launcher(index)
        return got


def on_its_card(fn):
    """`fn` (a kernel library call taking tensors) run from a thread whose library state belongs to the card of those tensors."""
    def call(*args, **kwargs):
        card = _card_of(args, kwargs)
        if card is None:
            return fn(*args, **kwargs)
        home = _HOMES.setdefault(threading.get_ident(), card)
        if home == card:
            return fn(*args, **kwargs)
        return _launcher(card).call(fn, args, kwargs)
    call.__wrapped__ = fn
    call.__name__ = getattr(fn, "__name__", "call")
    return call


class Routed:
    """A kernel module whose functions are wrapped with `on_its_card`; everything else passes through."""

    def __init__(self, module):
        self._module = module
        self._wrapped = {}

    def __getattr__(self, name):
        value = getattr(self._module, name)
        if not callable(value) or isinstance(value, type):
            return value
        got = self._wrapped.get(name)
        if got is None or got.__wrapped__ is not value:
            got = self._wrapped[name] = on_its_card(value)
        return got
