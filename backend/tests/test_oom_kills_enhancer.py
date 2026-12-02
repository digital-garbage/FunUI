import subprocess
import sys

import torch

from backend.memory import Memory


def test_an_out_of_memory_ends_the_enhancer_process_first():
    mem = Memory(device="cpu")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    state = {"loaded": True}

    def kill():
        had = state["loaded"]
        proc.terminate()
        proc.wait(10)
        state["loaded"] = False
        return had
    mem.add_killer(kill)
    assert mem.kill() is True
    assert proc.poll() is not None and state["loaded"] is False
    assert mem.kill() is False                  # nothing left to end: a second out-of-memory does not claim it freed anything
