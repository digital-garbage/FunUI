import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.modules import ModuleRun, Stations
from core import log, log_policy


def test_diagnostics_are_optional_without_changing_generation_records(monkeypatch, caplog):
    from engine.models.h3.server import _say
    caplog.set_level(logging.INFO)
    lines = []
    ctx = SimpleNamespace(say=lines.append, stage_marks=[])
    run = ModuleRun("test", {}, None, ctx)
    for verbose in (False, True):
        monkeypatch.setattr(log_policy, "xverbose", verbose)
        _say(ctx, "loading 10 GB", compact="Loading model")
        _say(ctx, "640x480")
        run.note("attention calls")
        run.note("adapter not applied")
        assert ("attention calls" in caplog.text) == verbose
        assert "adapter not applied" in caplog.text
    assert lines == ["Loading model", "loading 10 GB", "640x480"]
    assert len(ctx.stage_marks) == len(run.notes) == 4


def test_local_transfer_detail_and_alerts(monkeypatch):
    from client.runs import _log_notes
    entries = []
    monkeypatch.setattr(log, "info", lambda _, message: entries.append(message))
    monkeypatch.setattr(log, "alert", lambda _, message: entries.append(message))
    for verbose in (False, True):
        monkeypatch.setattr(log_policy, "xverbose", verbose)
        _log_notes(["Transfer: 12 MB/s", "Module: reference left out"])
    assert entries == ["reference left out", "12 MB/s", "reference left out"]


def test_enhancement_list_omits_idle_modules():
    stations = Stations({}, {})
    stations.steps = [("post", key, None, {}) for key in ("a", "b")]
    stations.titles = {"a": "Idle", "b": "Active"}
    stations.idle["a"] = lambda _: True
    assert list(stations.enhancements()) == ["Active"]


def test_local_flag_reaches_backend_worker(monkeypatch, tmp_path):
    from client import launch
    from backend import __main__ as server, supervisor
    monkeypatch.setattr(log_policy, "xverbose", True)
    calls = []
    monkeypatch.setattr(launch.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(launch, "wait_healthy", lambda *args, **kw: None)
    launch.local(tmp_path, port=8190)
    assert "--xverbose" in calls[0]
    monkeypatch.setattr(supervisor, "free_port", lambda: 8191)
    stub = SimpleNamespace(run=lambda: None, kill=lambda: None, renew=False)
    monkeypatch.setattr(supervisor, "Supervisor", lambda *a, **kw: stub)
    monkeypatch.setattr(server, "_hold_port", lambda *a: None)
    monkeypatch.setenv("FUNUI_REQUIREMENTS", "")          # main() sets it for the process: this makes the test put it back when it ends
    server.main(["--root", str(tmp_path), "--xverbose"])
    assert "--xverbose" in stub.worker_args


def _constant_text(node):
    return " ".join(c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str))


def test_every_line_said_about_a_caught_error_shows_without_xverbose():
    """A line written while an error is being handled must count as a problem, or the normal log drops it."""
    root = Path(__file__).resolve().parents[2]
    hidden, seen = [], 0
    for folder in ("backend", "client", "core", "engine", "modules"):
        for path in (root / folder).rglob("*.py"):
            if "tests" in path.parts:
                continue
            for handler in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(handler, ast.ExceptHandler):
                    continue
                for call in ast.walk(handler):
                    if not isinstance(call, ast.Call) or not call.args:
                        continue
                    name = getattr(call.func, "attr", getattr(call.func, "id", ""))
                    if name not in ("note", "say", "_say"):
                        continue
                    text = _constant_text(call.args[1] if name != "say" and len(call.args) > 1 else call.args[0])
                    if text:
                        seen += 1
                        if not log_policy.alert(text):
                            hidden.append(f"{path.relative_to(root)}:{call.lineno} {text}")
    assert seen > 20
    assert not hidden


@pytest.mark.parametrize("line", [
    "the fast video decoder did not run on this card, the plain one did (x)",
    "the latent upscaler was left out: x. The hand-over is enlarged by Bicubic instead.",
    "fp4 was NOT used in this run: it only serves the small first stage of Two stages",
    "SLOWER than usual: these fast kernels failed earlier and stay off until the backend restarts: x",
    "never sparsified: 4 attention calls ran dense (x)",
    "the other cards could not take the blocks",
])
def test_fallbacks_show_and_reach_the_backend_log(monkeypatch, caplog, line):
    from backend.runner import JobContext
    monkeypatch.setattr(log_policy, "xverbose", False)
    ctx = JobContext.__new__(JobContext)
    ctx.job_id, ctx.stations = "0123456789", None
    with caplog.at_level("WARNING"):
        ctx.note("MiniMax H3", line)
    assert line in caplog.text


@pytest.mark.parametrize("line", ["spectral hand-over at noise level 0.909: the full size starts at 0.934 (spectral sets this itself, in place of the back-up setting)",
                                  "forced strength: set by hand, so your ratings are left aside and nothing is learned from this clip",
                                  "pi-H3, 8 steps; its own sampler and steps replace the chosen ones", "12 MB/s", "flow shift 5 (video), 2 (audio)", "3 positions a frame instead of 4 at the full size"])
def test_ordinary_lines_stay_out(line):
    assert not log_policy.alert(line)
