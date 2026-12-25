import logging
from types import SimpleNamespace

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
