"""The settings screens' small server calls: the torch chip and the Veda predictor files."""
import time

import pytest

from backend import system_routes as sr


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("FUNUI_MODELS", str(tmp_path))
    sr._state.clear()
    return tmp_path


def test_the_listing_says_what_is_there_and_what_is_not(models):
    got = sr.listing()
    assert got["files"] == [] and [m["state"] for m in got["models"]] == ["absent", "absent"]
    assert got["license"]["name"] == "MiniMax H3 Community License"
    (models / "veda").mkdir()
    (models / "veda" / sr.MODELS[0]["file"]).write_bytes(b"x")
    (models / "veda" / "half.safetensors.part").write_bytes(b"x")
    got = sr.listing()
    assert got["files"] == [sr.MODELS[0]["file"]] and [m["state"] for m in got["models"]] == ["ready", "absent"]


def test_a_download_starts_once_and_ends_ready_or_with_its_reason(models):
    seen = []

    def good(url, dest, progress, size=None, sha256=None):
        seen.append((url, size, sha256))
        dest.write_bytes(b"data")
        progress(4, 4)
    assert sr.download("nope", good) is False
    assert sr.download("t2va", good) is True
    for _ in range(50):
        if sr.listing()["models"][0]["state"] != "downloading":
            break
        time.sleep(0.05)
    row = sr.listing()["models"][0]
    assert row["state"] == "ready" and seen[0][0].startswith("https://huggingface.co/Veda-Sparse/") and seen[0][2] == sr.MODELS[0]["sha256"]
    assert sr.download("t2va", good) is False                      # there already

    def bad(url, dest, progress, size=None, sha256=None):
        raise OSError("the file does not match its published checksum: it was not kept")
    assert sr.download("r2va", bad) is True
    for _ in range(50):
        if sr.listing()["models"][1]["state"] != "downloading":
            break
        time.sleep(0.05)
    row = sr.listing()["models"][1]
    assert row["state"] == "error" and "checksum" in row["error"]


def test_no_card_means_no_slow_int8_warning():
    assert sr.slow_int8_build() is None


def test_the_kernel_timing_says_so_when_there_is_no_card():
    from backend import readiness
    rows = readiness.collect(True)
    assert rows and rows[0]["level"] in ("warn", "ok")
    assert any("graphics card" in r["text"] or "Timing on" in r["text"] for r in rows)


def _ask(server, method, path, body=None):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        client = TestClient(TestServer(server.app()))
        await client.start_server()
        try:
            got = await client.request(method, path, json=body)
            return got.status, await got.json()
        finally:
            await client.close()
    return asyncio.run(go())


def test_nothing_starts_during_a_torch_switch_and_the_backend_goes_on_when_it_failed(tmp_path, monkeypatch):
    from backend.tests.test_api import make
    server = make(tmp_path / "srv")
    restarts = []
    server.restart_fn = lambda: restarts.append(1)
    server.installing.add("x")
    assert "add-on" in server._begin_swap() and not server.queue.paused
    server.installing.clear()
    assert server._begin_swap() == "" and server.restart_scheduled
    status, got = _ask(server, "POST", "/api/restart", {"mode": "keep"})
    assert status == 409
    from backend.jobs import Paused
    from backend.tests.test_jobs import manifest
    with pytest.raises(Paused, match="Torch is being switched"):
        server.queue.submit(manifest())
    server._finish_swap(False)
    assert server.queue.submit(manifest()) and not server.restart_scheduled and not restarts
    assert "running or waiting" in server._begin_swap()                # the job above waits


def test_the_restart_after_a_torch_switch_waits_for_an_upscale(tmp_path, monkeypatch):
    from backend.tests.test_api import make
    server = make(tmp_path / "srv")
    order, left = [], [1, 1, 0]
    server.restart_fn = lambda: order.append("restart")
    monkeypatch.setattr(server.tools, "busy", lambda: (order.append("asked"), left.pop(0))[1])
    monkeypatch.setattr(time, "sleep", lambda s: None)
    server._finish_swap(True)
    assert order == ["asked", "asked", "asked", "restart"]


def test_the_backend_is_not_stopped_while_its_packages_change(tmp_path, monkeypatch):
    from backend.tests.test_api import make
    server = make(tmp_path / "srv")
    monkeypatch.setattr(server, "_do_stop", lambda: None)
    assert _ask(server, "GET", "/api/health")[1]["held"] == ""
    assert server._begin_swap() == ""
    status, got = _ask(server, "POST", "/api/stop", {"drop_queue": True})
    assert status == 409 and "Torch is being switched" in got["error"] and _ask(server, "GET", "/api/health")[1]["held"] == got["error"]
    server._finish_swap(False)
    server.installing.add("x")
    assert "add-on" in _ask(server, "GET", "/api/health")[1]["held"]
    server.installing.clear()
    assert _ask(server, "POST", "/api/stop", {})[0] == 202


def test_an_update_of_the_code_is_not_cut_by_stop(tmp_path, monkeypatch):
    from backend import app as backend_app
    from backend.tests.test_api import make
    server = make(tmp_path / "srv")
    server.restart_fn = lambda: None
    seen = []

    def move(branch, commit):
        seen.append(server._cannot_leave())
        return {"moved": False}
    monkeypatch.setattr(backend_app, "move_code", move)
    _ask(server, "POST", "/api/update", {"branch": "stable"})
    assert "new version" in seen[0] and server._cannot_leave() == ""


def test_a_failed_addon_says_what_pip_said(tmp_path, monkeypatch):
    from core import addons, update
    from backend.tests.test_api import make
    server = make(tmp_path / "srv")
    monkeypatch.setattr(addons, "STATE_FILE", tmp_path / "addons.json", raising=False)
    monkeypatch.setattr(addons, "_present", lambda a: False)
    wrote = []
    monkeypatch.setattr(addons, "_read", lambda: {})
    monkeypatch.setattr(addons, "_write", lambda d: wrote.append(d) or True)
    monkeypatch.setattr(update, "install_lines", lambda *a, **k: {"ran": True, "ok": False, "reason": "No matching distribution found for spacy",
                                                                    "detail": "Could not install: spacy.\n\nTo do it yourself:\n  python -m pip install spacy"})
    aid = addons.ADDONS[0]["id"]
    server._install_addon(aid)
    end = time.time() + 10
    while server.installing and time.time() < end:
        time.sleep(0.02)
    assert server.maint["error"].endswith("could not be installed: No matching distribution found for spacy")
    assert wrote[-1]["failed"][aid] == "No matching distribution found for spacy"
