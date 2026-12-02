"""A llama-server an earlier backend left behind is ended, and one that is not a llama-server is left alone."""
import subprocess
import sys
import time

import pytest

from engine.modules.prompt_enhancer import prism

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


def _sleeper(tag):
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", tag])


def test_reap_ends_a_listed_leftover_and_spares_other_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(prism, "PIDFILE", str(tmp_path / "servers.json"))
    leftover, other = _sleeper("llama-server"), _sleeper("something-else")
    try:
        prism._remember(leftover.pid)
        prism._remember(other.pid)
        assert prism.reap() == 1
        leftover.wait(10)
        assert leftover.poll() is not None and other.poll() is None
        assert prism._owners() == []
    finally:
        for p in (leftover, other):
            p.kill()
            p.wait()


def test_stop_all_ends_what_this_process_started(tmp_path, monkeypatch):
    monkeypatch.setattr(prism, "PIDFILE", str(tmp_path / "servers.json"))
    proc = _sleeper("llama-server")
    prism._RUNNING.append(proc)
    prism._remember(proc.pid)
    prism.stop_all()
    assert proc.poll() is not None and prism._RUNNING == [] and prism._owners() == []


def test_the_engine_gives_the_card_back_only_when_nothing_is_writing():
    from engine.modules.prompt_enhancer import engine as eng
    e = eng.Engine()
    assert e.yield_card() is False                           # nothing loaded: nothing freed
    e.model = object()
    place = e.turns.take()[0]                                # a request is being served
    e.turns.wait(place)
    assert e.yield_card() is False and e.model is not None
    e.turns.release(place)
    assert e.yield_card() is True and e.model is None
