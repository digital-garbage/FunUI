"""A closed terminal ends FunUI the way Ctrl+C does; one started with nohup carries on."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SAYS = """import asyncio, pathlib, signal, sys
from aiohttp import web
from core.leaving import hang_up_is_stop
hang_up_is_stop()
async def ready(app): pathlib.Path(sys.argv[1]).touch()
app = web.Application(); app.on_startup.append(ready)
try:
    web.run_app(app, host="127.0.0.1", port=0, print=None)
finally:
    pathlib.Path(sys.argv[2]).touch()
"""


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="this system has no hang-up signal")
@pytest.mark.parametrize("nohup", [False, True])
def test_a_hang_up_closes_cleanly_and_is_ignored_when_the_process_was_told_to(tmp_path, nohup):
    ready, left = tmp_path / "ready", tmp_path / "left"
    proc = subprocess.Popen([sys.executable, "-c", SAYS, str(ready), str(left)], cwd=ROOT,
                            preexec_fn=(lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN)) if nohup else None)
    try:
        for _ in range(400):
            if ready.exists():
                break
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGHUP)
        if nohup:
            time.sleep(0.5)
            assert proc.poll() is None
        else:
            proc.wait(20)
            assert left.exists()
    finally:
        proc.kill()
        proc.wait()


def test_every_process_of_funui_takes_a_hang_up_this_way():
    for name in ("backend/supervisor.py", "backend/__main__.py", "client/web.py"):
        assert "hang_up_is_stop()" in (ROOT / name).read_text(), name
