"""Says in the log when the server stops answering and what every thread was doing, so a stall names its own cause.

The event loop beats every half second. A watching thread notices when the beat is late and writes the stack of each thread once per stall,
then says how long the stall lasted. Both run only as long as Python gets to run: a native call that holds the interpreter shows up
afterwards, as a long stall whose stacks end at that call.
"""

import asyncio
import logging
import sys
import threading
import time
import traceback

log = logging.getLogger("funui.stall")

BEAT = 0.5
LATE = 3.0


class StallWatch:
    def __init__(self, beat: float = BEAT, late: float = LATE):
        self.beat, self.late = beat, late
        self.last = time.monotonic()
        self.stalled_since = None
        self.stop = False

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        async def tick():
            while not self.stop:
                self.last = time.monotonic()
                await asyncio.sleep(self.beat)
        loop.create_task(tick())
        threading.Thread(target=self._watch, daemon=True, name="funui-stall-watch").start()

    def _watch(self) -> None:
        while not self.stop:
            time.sleep(self.beat)
            self.check(time.monotonic())

    def check(self, now: float) -> None:
        behind = now - self.last
        if behind > self.late and self.stalled_since is None:
            self.stalled_since = self.last
            log.warning("The server stopped answering %.0f s ago. What each thread is doing:\n%s", behind, self.stacks())
        elif behind <= self.late and self.stalled_since is not None:
            log.warning("The server answers again after a stall of about %.0f s.", now - self.stalled_since)
            self.stalled_since = None

    @staticmethod
    def stacks() -> str:
        names = {t.ident: t.name for t in threading.enumerate()}
        out = []
        for ident, frame in sys._current_frames().items():
            if ident == threading.get_ident():
                continue
            lines = traceback.format_stack(frame)[-6:]
            out.append(f"--- {names.get(ident, ident)}\n" + "".join(lines).rstrip())
        return "\n".join(out)
