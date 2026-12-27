"""Starting a run: the plan is checked by name, the media goes up, the run is followed from the backend's own record."""

import asyncio
import io
import json
import time
import types

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from core import config, media
from client.training import run as T
from client.training import store


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAINING_DIR", tmp_path / "training")
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")


def png(color):
    out = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(out, "PNG")
    return out.getvalue()


def make_set():
    ids = [media.save_upload(f"{i}.png", png((i * 40, 10, 10)))["id"] for i in range(2)]
    store.create("cats")
    store.add("cats", [{"src": {"kind": "bin", "id": i}, "caption": f"cat {n}", "label": "own"} for n, i in enumerate(ids)])


PIPELINE = [{"id": "model", "inputs": {"family": "h3", "denoiser": "d.safetensors", "text_encoder": "t.safetensors", "video_vae": "video_vae.safetensors", "audio_vae": "audio_vae.safetensors"}}]


def caps(train=True):
    from backend.runner import model_families
    files = [{"name": n, "kind": k, "sha256": (n[0] * 64)} for n, k in
             (("d.safetensors", "denoiser"), ("t.safetensors", "text_encoder"), ("video_vae.safetensors", "vae"), ("audio_vae.safetensors", "vae"))]
    return {"families": {f: d.to_public() for f, (d, _p) in model_families().items()},
            "models": files, "providers": {}, "training": {"h3": {"title": "MiniMax H3"}} if train else {}}


def test_a_plan_says_what_is_missing_by_name():
    make_set()
    assert T.plan_request("", PIPELINE, {}, caps())[1] == ["Pick a training set first."]
    assert "Connect a backend" in T.plan_request("cats", PIPELINE, {}, {})[1][0]
    assert "cannot train" in T.plan_request("cats", PIPELINE, {}, caps(train=False))[1][0]
    assert "there is no training set" in T.plan_request("nothere", PIPELINE, {}, caps())[1][0]


def test_a_good_plan_holds_the_model_files_the_items_and_the_settings():
    make_set()
    request, problems = T.plan_request("cats", PIPELINE, {"steps": 7, "rank": 4, "name": "x", "junk": 1, "preview_strength": 2}, caps())
    assert problems == [] and request["set"] == "cats" and request["model"]["family"] == "h3"
    assert set(request["model"]["files"]) == {"denoiser", "text_encoder", "video_vae", "audio_vae"}
    assert request["settings"] == {"steps": 7, "rank": 4, "name": "x"}
    assert [i["caption"] for i in request["items"]] == ["cat 0", "cat 1"] and all(i["kind"] == "image" for i in request["items"])


class Conn:
    def __init__(self):
        self.have, self.sent, self.posted, self.snapshot = set(), [], [], {"state": "training", "run": "abcdef012345", "step": 2, "total": 9, "loss": [1.0], "loss_from": 0}

    def has(self, sha):
        return sha in self.have, 0

    def upload(self, path, sha=None, **_):
        self.have.add(sha)
        self.sent.append(path.name)

    def _request(self, method, path, body=None, headers=None, timeout=30):
        if path.endswith("/check"):
            return 404, {}, b"{}"                      # a backend from before this question existed
        if method == "POST":
            self.posted.append(json.loads(body))
            return 200, {}, b'{"run": "abcdef012345"}'
        return 200, {}, json.dumps(self.snapshot).encode()


def test_start_sends_the_media_once_then_the_page_follows_the_backends_record():
    make_set()
    conn = Conn()
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=conn))
    table = web.RouteTableDef()
    T.register(table, "", backend, lambda b: caps())
    request, _ = T.plan_request("cats", PIPELINE, {"steps": 9}, caps())

    async def go():
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            conn.snapshot, kept = {"state": "idle", "run": "", "step": 0, "total": 0, "loss": [], "loss_from": 0}, conn.snapshot
            assert (await (await c.get("/api/m/training_lora/run")).json())["state"] == "idle"
            conn.snapshot = kept
            assert (await c.post("/api/m/training_lora/start", json={"request": {}})).status == 400
            assert (await c.post("/api/m/training_lora/start", json={"request": request})).status == 200
            for _ in range(100):
                snap = await (await c.get("/api/m/training_lora/run")).json()
                if snap["run"] == "abcdef012345":
                    break
                await asyncio.sleep(0.05)
            assert snap["state"] == "training" and snap["step"] == 2 and not getattr(backend, "caps_changed", False)
            conn.snapshot = {**kept, "state": "paused", "paused": {"preview": "p.safetensors"}}
            await c.get("/api/m/training_lora/run")
            assert backend.caps_changed is True          # a LoRA file was written: the next run asks for the files again
            backend.caps_changed = False
            await c.get("/api/m/training_lora/run")
            assert backend.caps_changed is False          # once per pause
            backend.session = None
            assert (await (await c.get("/api/m/training_lora/run")).json())["no_backend"] is True
    asyncio.run(go())
    assert sorted(conn.sent) == ["0.png", "1.png"] or len(conn.sent) == 2
    body = conn.posted[0]
    assert body["set"] == "cats" and [i["caption"] for i in body["items"]] == ["cat 0", "cat 1"] and all(len(i["asset"]) == 64 for i in body["items"])
    assert body["settings"] == {"steps": 9}


def test_settings_the_backend_refuses_are_said_before_anything_is_sent():
    from backend.training.trainer import TrainError, settings_of
    make_set()

    class Asked(Conn):
        def _request(self, method, path, body=None, headers=None, timeout=30):
            if not path.endswith("/check"):
                return super()._request(method, path, body, headers, timeout)
            try:
                settings_of(json.loads(body)["settings"])
            except TrainError as exc:
                return 400, {}, json.dumps({"why": str(exc)}).encode()
            return 200, {}, b'{"ok": true}'
    conn = Asked()
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=conn))
    table = web.RouteTableDef()
    T.register(table, "", backend, lambda b: caps())
    bad, _ = T.plan_request("cats", PIPELINE, {"name": "x", "algorithm": "OFT", "rank": 1}, caps())
    good, _ = T.plan_request("cats", PIPELINE, {"name": "x"}, caps())

    async def go():
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            got = await c.post("/api/m/training_lora/start", json={"request": bad})
            assert got.status == 400 and "OFT needs a rank of 2" in (await got.json())["why"] and not conn.sent and not conn.posted
            assert (await c.post("/api/m/training_lora/start", json={"request": good})).status == 200
            for _ in range(200):
                if conn.posted:
                    break
                await asyncio.sleep(0.05)
    asyncio.run(go())
    assert len(conn.sent) == 2 and len(conn.posted) == 1


def test_a_stop_while_the_set_is_sent_means_no_run_and_a_later_one_goes_to_the_backend():
    import threading
    make_set()
    gate, asked = threading.Event(), []

    class Slow(Conn):
        def upload(self, path, sha=None, should_stop=lambda: False, **_):
            self.sent.append(path.name)
            for _ in range(500):
                if gate.is_set() or should_stop():
                    return sha
                gate.wait(0.01)

        def _request(self, method, path, body=None, headers=None, timeout=30):
            if method == "POST" and not path.endswith("/check"):
                asked.append(path.rsplit("/", 1)[-1])
                return 200, {}, b'{"stopped": true}'
            return super()._request(method, path, body, headers, timeout)
    conn = Slow()
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=conn))
    table = web.RouteTableDef()
    T.register(table, "", backend, lambda b: caps())
    request, _ = T.plan_request("cats", PIPELINE, {"steps": 9}, caps())

    async def go():
        app = web.Application()
        app.add_routes(table)
        at = "/api/m/training_lora"
        async with TestClient(TestServer(app)) as c:
            await c.post(at + "/start", json={"request": request})
            assert "Sending" in (await (await c.get(at + "/run")).json())["message"]
            for _ in range(250):                                     # a busy machine may take a moment to begin the first file
                if conn.sent:
                    break
                await asyncio.sleep(0.02)
            assert await (await c.post(at + "/run/stop", json={})).json() == {"stopped": True}
            await asyncio.sleep(0.2)
            assert len(conn.sent) == 1 and not asked                 # the rest stayed here, and the backend was never asked to start
            gate.set()
            assert (await c.post(at + "/start", json={"request": request})).status == 200       # nothing is in the way of the next one
            for _ in range(100):
                if asked:
                    break
                await asyncio.sleep(0.02)
            await c.post(at + "/run/stop", json={})
    asyncio.run(go())
    assert asked == ["start", "stop"]


def test_a_failed_sending_is_told_for_a_while_and_then_the_backends_record_counts_again(monkeypatch):
    s = T.Sending()
    s.update(s.begin(1), error="no room")
    assert s.snapshot(9)["state"] == "error" == s.snapshot(9)["state"]
    now = T.time.time()
    monkeypatch.setattr(T, "time", types.SimpleNamespace(time=lambda: now + T.ERROR_STAYS + 1))
    assert s.snapshot(9) is None


def test_a_refusal_from_the_backend_is_shown_as_the_runs_error():
    make_set()

    class Refusing(Conn):
        def _request(self, method, path, body=None, headers=None, timeout=30):
            if method == "POST":
                return 409, {}, b'{"why": "A training run is going on already."}'
            return super()._request(method, path, body, headers, timeout)
    conn = Refusing()
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=conn))
    table = web.RouteTableDef()
    T.register(table, "", backend, lambda b: caps())
    request, _ = T.plan_request("cats", PIPELINE, {"steps": 9}, caps())

    async def go():
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            await c.post("/api/m/training_lora/start", json={"request": request})
            for _ in range(100):
                snap = await (await c.get("/api/m/training_lora/run")).json()
                if snap["state"] == "error":
                    break
                await asyncio.sleep(0.05)
            assert snap["state"] == "error" and "going on already" in snap["error"]
    asyncio.run(go())
