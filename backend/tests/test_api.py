"""The HTTP API, with a stand-in runner, plus one real SD 1.5 job end to end when the weights are here."""

import asyncio
import hashlib
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
torch = pytest.importorskip("torch")

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from backend.app import Server  # noqa: E402
from backend.assets import Assets  # noqa: E402
from backend.jobs import Queue  # noqa: E402
from backend.model_files import Library  # noqa: E402

from .test_jobs import manifest  # noqa: E402


class FakeRunner:
    device = torch.device("cpu")
    families = {}
    modules = {}

    def __init__(self, assets):
        self.assets = assets

    def missing_assets(self, m):
        return [i["sha256"] for items in (m.get("inputs", {}).get("media") or {}).values() for i in items
                if not self.assets.has(i["sha256"])]

    def __call__(self, job, control):
        for i in range(3):
            control.check_cancel()
            control.progress(i + 1, 3)
            time.sleep(0.02)
        return {"picture": [self.assets.put(b"result " + job.id.encode(), "image/png")]}


def make(tmp_path, runner=None, **kw):
    assets = Assets(tmp_path / "data")
    runner = runner or FakeRunner(assets)
    queue = Queue(tmp_path / "state", runner, "t", ready=lambda j: not runner.missing_assets(j.manifest))
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    return Server(queue, runner, assets, lib, tmp_path / "state", "t", **kw)


def run(server, body):
    async def go():
        server.queue.start()
        client = TestClient(TestServer(server.app()))
        await client.start_server()
        try:
            return await body(client)
        finally:
            await client.close()
            server.queue.stop()
    return asyncio.run(go())


async def until(client, job_id, state, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        job = await (await client.get(f"/api/jobs/{job_id}")).json()
        if job["state"] == state:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job never reached {state}: {job}")


def test_job_round_trip_with_events(tmp_path):
    server = make(tmp_path)

    async def body(c):
        ws = await c.ws_connect("/api/events")
        hello = await ws.receive_json()
        assert hello["type"] == "hello"
        r = await c.post("/api/jobs", json=manifest())
        assert r.status == 201
        job = (await r.json())["job"]
        done = await until(c, job["id"], "done")
        seen = set()
        while "done" not in seen:
            e = await asyncio.wait_for(ws.receive_json(), 5)
            seen.add(e.get("job", {}).get("state") if e["type"] == "job" else e["type"])
        assert "progress" in seen
        pic = done["results"]["picture"][0]
        r = await c.get(f"/api/assets/{pic}")
        assert r.status == 200 and (await r.read()).startswith(b"result")
        await ws.close()

    run(server, body)


def test_upload_in_chunks_then_job_waiting_for_it_runs(tmp_path):
    server = make(tmp_path)
    data = os.urandom(300_000)
    sha = hashlib.sha256(data).hexdigest()
    m = manifest()
    m["inputs"]["media"] = {"source_image": [{"sha256": sha, "name": "a.png"}]}

    async def body(c):
        r = await c.post("/api/jobs", json=m)
        job = (await r.json())
        assert job["waiting_for"] == [sha]
        assert (await c.head(f"/api/assets/{sha}")).status == 404
        r = await c.put(f"/api/assets/{sha}?offset=0&size={len(data)}", data=data[:100_000])
        assert (await r.json()) == {"offset": 100_000, "done": False}
        head = await c.head(f"/api/assets/{sha}")
        assert head.headers["Upload-Offset"] == "100000"
        assert (await c.get(f"/api/jobs/{job['job']['id']}")).status == 200
        assert (await (await c.get(f"/api/jobs/{job['job']['id']}")).json())["state"] == "queued"
        r = await c.put(f"/api/assets/{sha}?offset=100000&size={len(data)}", data=data[100_000:])
        assert (await r.json())["done"] is True
        await until(c, job["job"]["id"], "done")
        r = await c.put(f"/api/assets/{'0' * 64}?offset=0&size=3", data=b"abc")
        assert r.status == 409

    run(server, body)


def test_cancel_reorder_and_bad_jobs(tmp_path):
    server = make(tmp_path)

    async def body(c):
        assert (await c.post("/api/jobs", data=b"{nope")).status == 400
        bad = manifest()
        bad["size"]["width"] = 0
        r = await c.post("/api/jobs", json=bad)
        assert r.status == 422 and "width" in (await r.json())["error"]
        ids = [(await (await c.post("/api/jobs", json=manifest(i))).json())["job"]["id"] for i in range(1, 5)]
        listing = await (await c.get("/api/jobs")).json()
        waiting = [j["id"] for j in listing["queued"]]
        r = await c.patch("/api/queue", json={"order": waiting[::-1]})
        assert r.status == 200
        assert (await c.patch("/api/queue", json={"order": waiting[:1]})).status == 409
        await c.delete(f"/api/jobs/{ids[-1]}")
        for i in ids:
            job = await (await c.get(f"/api/jobs/{i}")).json()
            assert job["state"] in ("queued", "running", "done", "cancelled")
        assert (await c.delete(f"/api/jobs/{'f' * 64}")).status == 404

    run(server, body)


def test_key_needed_through_a_proxy_and_from_other_sites(tmp_path):
    server = make(tmp_path)

    async def body(c):
        assert (await c.get("/api/health")).status == 200                     # same machine, straight
        r = await c.get("/api/health", headers={"CF-Connecting-IP": "1.2.3.4"})
        assert r.status == 401                                                  # a tunnel on this machine is not "local"
        r = await c.get("/api/health", headers={"X-Forwarded-For": "1.2.3.4", "Authorization": f"Bearer {server.key}"})
        assert r.status == 200
        r = await c.get("/api/health", headers={"Host": "rebind.example"})
        assert r.status == 401                                                  # a page that rebinds a name to 127.0.0.1
        r = await c.get("/fun/", headers={"CF-Connecting-IP": "1.2.3.4"})
        assert r.status == 403 and "link" in (await r.text())
        r = await c.get(f"/fun/?key={server.key}", headers={"CF-Connecting-IP": "1.2.3.4"}, allow_redirects=False)
        assert r.status == 302 and r.headers["Location"] == "/fun/" and "funui_key" in r.cookies
        r = await c.post("/api/jobs", json=manifest(), headers={"Origin": "https://evil.example"})
        assert r.status == 403
        with pytest.raises(Exception):
            await c.ws_connect("/api/events", headers={"Origin": "https://evil.example"})
        r = await c.get("/api/health", headers={"Origin": f"http://{c.host}:{c.port}"})
        assert r.status == 200
        r = await c.get("/api/health", headers={"CF-Connecting-IP": "1.2.3.4"})
        assert r.status == 200                                                  # the cookie from the link opens it now

    run(server, body)


def test_always_key(tmp_path):
    server = make(tmp_path, always_key=True)

    async def body(c):
        assert (await c.get("/api/health")).status == 401
        assert (await c.get("/api/health", headers={"Authorization": f"Bearer {server.key}"})).status == 200

    run(server, body)


CKPT = Path(os.environ.get("FUNUI_SD15", "sd15.safetensors"))


@pytest.mark.skipif(not CKPT.exists(), reason="SD 1.5 checkpoint missing")
def test_real_sd15_job_through_the_api(tmp_path):
    from backend.__main__ import BACKEND_VERSION, build
    comfy = tmp_path / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "models" / "checkpoints").mkdir(parents=True)
    (comfy / "models" / "checkpoints" / "sd15.safetensors").symlink_to(CKPT)
    server = build(tmp_path / "funui", comfy=[str(comfy)], guess_comfy=False, device="cpu")
    files = [f for f in server.library.listing() if f["name"] == "sd15.safetensors"]
    assert files and files[0]["source"].startswith("comfyui")
    sha = server.library.hash(next(iter(server.library.files.values())))
    m = manifest(seed=42, version=BACKEND_VERSION)
    m["model"]["files"]["denoiser"]["sha256"] = sha
    m["inputs"]["prompt"] = "a red bicycle leaning on a brick wall, photo"
    m["size"].update(width=256, height=256)
    m["sampling"] = {"steps": 4, "cfg": 7.0, "sampler": "dpmpp_2m", "schedule": "karras"}

    async def body(c):
        caps = await (await c.get("/api/capabilities")).json()
        assert "sd15" in caps["families"]
        job = (await (await c.post("/api/jobs", json=m)).json())["job"]
        done = await until(c, job["id"], "done", timeout=300)
        png = await (await c.get(f"/api/assets/{done['results']['picture'][0]}")).read()
        from io import BytesIO
        from PIL import Image
        img = Image.open(BytesIO(png))
        assert img.size == (256, 256) and img.info["funui_job"] == job["id"]
        assert done["progress"] == {"done": 4, "total": 4, "stage": "sample"}
        # the same request again is the same job, with the same result and no new run
        again = (await (await c.post("/api/jobs", json=m)).json())["job"]
        assert again["id"] == job["id"] and again["results"] == done["results"]
        bad = dict(m, sampling={"steps": 4, "sampler": "nope"})
        failed = await until(c, (await (await c.post("/api/jobs", json=bad)).json())["job"]["id"], "failed")
        assert "no sampler" in failed["error"]["reason"]
        return img

    img = run(server, body)
    img.save(tmp_path / "out.png")


def test_restart_refuses_while_busy_and_cleans_temp_only(tmp_path):
    import threading as th
    gate = th.Event()

    class Slow(FakeRunner):
        def __call__(self, job, control):
            while not gate.is_set():
                control.check_cancel()
                time.sleep(0.01)
            return super().__call__(job, control)

    restarted = []
    server = make(tmp_path)
    server.runner = Slow(server.assets)
    server.queue.runner = server.runner
    server.restart_fn = lambda: restarted.append(1)
    kept = server.assets.put(b"a result")
    (server.assets.temp / "scratch").write_bytes(b"x")

    async def body(c):
        assert (await c.post("/api/restart", json={"mode": "sideways"})).status == 400
        server.installing.add("fake")
        installing = await c.post("/api/restart", json={"mode": "clean"})
        assert installing.status == 409 and "installing" in (await installing.json())["error"]
        server.installing.clear()
        job = (await (await c.post("/api/jobs", json=manifest())).json())["job"]
        await until(c, job["id"], "running")
        r = await c.post("/api/restart", json={"mode": "clean"})
        assert r.status == 409 and (await r.json())["running"] == 1
        assert (server.assets.temp / "scratch").exists()          # refused before touching anything
        r = await c.post("/api/restart", json={"mode": "clean", "drop_queue": True})
        assert r.status == 202 and (await r.json())["temp_files_removed"] == 1
        assert (await c.post("/api/jobs", json=manifest(9))).status == 503
        await asyncio.sleep(0.5)
        assert restarted == [1]
        assert server.assets.has(kept) and not (server.assets.temp / "scratch").exists()
        assert (await (await c.get(f"/api/jobs/{job['id']}")).json())["state"] == "cancelled"

    run(server, body)


def test_addon_install_is_refused_after_restart_is_accepted(tmp_path, monkeypatch):
    from core import update
    _fake_addon(monkeypatch)
    installs = []
    restarted = []
    monkeypatch.setattr(update, "install_lines", lambda lines, **kwargs: installs.append(lines) or {"ran": True, "ok": True})
    server = make(tmp_path / "srv")
    server.restart_fn = lambda: restarted.append(True)

    async def body(client):
        restart = await client.post("/api/restart", json={"mode": "keep"})
        assert restart.status == 202
        install = await client.post("/api/addons", json={"id": "fake", "enabled": True})
        assert install.status == 409
        assert not server.installing
        await asyncio.sleep(0.4)
        assert restarted == [True]
        assert installs == []

    run(server, body)


def test_backend_update_and_addon_install_cannot_overlap(tmp_path, monkeypatch):
    import threading
    from backend import app as backend_app

    _fake_addon(monkeypatch)
    go = threading.Event()
    moves = []
    restarts = []
    server = make(tmp_path / "srv", restart_fn=lambda: restarts.append(True))

    def move(*args):
        moves.append(args)
        assert go.wait(5)
        return {"moved": True}

    monkeypatch.setattr(backend_app, "move_code", move)

    async def body(client):
        args = {"branch": "milestone", "commit": "123abc", "drop_queue": True}
        server.installing.add("fake")
        try:
            blocked = await client.post("/api/update", json=args)
            assert blocked.status == 409 and (await blocked.json())["installing"] == ["fake"]
            assert not moves
        finally:
            server.installing.clear()
        update = asyncio.create_task(client.post("/api/update", json=args))
        try:
            for _ in range(100):
                if moves:
                    break
                await asyncio.sleep(.01)
            assert moves
            assert (await client.post("/api/addons", json={"id": "fake", "enabled": True})).status == 409
            assert (await client.post("/api/restart", json={"mode": "keep"})).status == 409
        finally:
            go.set()
            response = await update
        assert response.status == 202
        await asyncio.sleep(.4)
        assert restarts == [True]

    run(server, body)


def test_only_one_restart_request_can_wait_for_temp_cleanup(tmp_path, monkeypatch):
    import threading
    entered = threading.Event()
    release = threading.Event()
    server = make(tmp_path / "srv")
    server.restart_fn = lambda: None

    def clean_temp():
        entered.set()
        release.wait(5)
        return 0

    monkeypatch.setattr(server.assets, "clean_temp", clean_temp)

    async def body(client):
        async def restart():
            return await client.post("/api/restart", json={"mode": "clean"})
        first = asyncio.create_task(restart())
        assert await asyncio.to_thread(entered.wait, 2)
        second = await client.post("/api/restart", json={"mode": "clean"})
        assert second.status == 409
        release.set()
        assert (await first).status == 202

    run(server, body)


def test_restart_unknown_queue_answer_counts_as_busy(tmp_path):
    server = make(tmp_path)
    server.restart_fn = lambda: None
    server.queue.counts = lambda: {"running": None}

    async def body(c):
        r = await c.post("/api/restart", json={"mode": "keep"})
        assert r.status == 409 and (await r.json()).get("unknown") is True

    run(server, body)


def test_failed_restart_leaves_the_server_working(tmp_path):
    server = make(tmp_path)

    def broken():
        raise OSError("no python here")

    server.restart_fn = broken

    async def body(c):
        ws = await c.ws_connect("/api/events")
        await ws.receive_json()
        assert (await c.post("/api/restart", json={"mode": "keep"})).status == 202
        kinds = set()
        while "restart_failed" not in kinds:
            kinds.add((await asyncio.wait_for(ws.receive_json(), 5))["type"])
        job = (await (await c.post("/api/jobs", json=manifest(7))).json())["job"]
        await until(c, job["id"], "done")
        await ws.close()

    run(server, body)


def test_a_restart_that_breaks_midway_unpauses(tmp_path):
    server = make(tmp_path)
    server.restart_fn = lambda: None

    def boom():
        raise PermissionError("read only")

    server.assets.clean_temp = boom

    async def body(c):
        r = await c.post("/api/restart", json={"mode": "clean"})
        assert r.status == 500
        assert (await c.post("/api/jobs", json=manifest(3))).status == 201

    run(server, body)


def test_odd_requests_get_4xx(tmp_path):
    server = make(tmp_path)

    async def body(c):
        m = manifest()
        m["inputs"]["media"] = ["x"]
        assert (await c.post("/api/jobs", json=m)).status == 422
        assert (await c.patch("/api/queue", json={"order": [1, "a"]})).status == 409
        assert (await c.put("/api/assets/XYZ?size=3&offset=0", data=b"abc")).status == 400
        r = await c.get("/fun/?key=stale", allow_redirects=False)
        assert r.status == 302                         # an old link on this machine just opens

    run(server, body)


def test_a_model_added_after_start_is_hashed_on_rescan(tmp_path):
    from .test_assets_and_models import _safetensors
    server = make(tmp_path)
    _safetensors(tmp_path / "models" / "checkpoints" / "late.safetensors")

    async def body(client):
        r = await client.post("/api/models/rescan")
        assert (await r.json())["models"][0]["name"] == "late.safetensors"
        for _ in range(100):
            listing = await (await client.get("/api/capabilities")).json()
            if listing["models"][0]["sha256"]:
                return listing["models"][0]["sha256"]
            await asyncio.sleep(0.05)
        return None

    assert run(server, body)


def test_stop_is_refused_while_jobs_wait_unless_they_are_dropped(tmp_path, monkeypatch):
    server = make(tmp_path)
    stopped = []
    monkeypatch.setattr(server, "_do_stop", lambda: stopped.append(True))
    monkeypatch.setattr(server, "_busy_now", lambda: {"running": ["j"], "waiting": []})

    async def body(client):
        refused = await client.post("/api/stop", json={})
        assert refused.status == 409 and "running" in (await refused.json())["error"]
        monkeypatch.setattr(server, "_busy_now", lambda: {"running": [], "waiting": []})
        ok = await client.post("/api/stop", json={})
        assert ok.status == 202
        await asyncio.sleep(0.5)

    run(server, body)
    assert stopped == [True]


def test_a_busy_port_is_waited_for_with_a_fresh_app_each_try(monkeypatch):
    import errno
    from aiohttp import web
    from backend import __main__ as m
    made, tries = [], []

    def fake_run(app, **kw):
        tries.append(app)
        if len(tries) < 3:
            raise OSError(errno.EADDRINUSE, "in use")
    monkeypatch.setattr(web, "run_app", fake_run)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    m._serve(lambda: made.append(object()) or made[-1], "127.0.0.1", 1)
    assert len(tries) == 3 and len({id(t) for t in tries}) == 3


def test_the_backend_tells_about_its_own_machine(tmp_path):
    async def body(client):
        r = await client.get("/api/system")
        data = await r.json()
        assert r.status == 200 and "host" in data and "memory" in data
    run(make(tmp_path), body)


def test_the_backend_log_is_written_and_served(tmp_path, monkeypatch):
    import sys
    from backend import logfile
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "backend.log").write_text("old run\n")
    path = logfile.install(tmp_path / "data")
    print("hello from the backend")
    print("Traceback (most recent call last):\n  File x\nValueError: no", file=sys.stderr)
    srv = make(tmp_path)

    async def body(client):
        got = await (await client.get("/api/log")).json()
        assert any("hello from the backend" in ln for ln in got["lines"]) and "error" in got["tones"]
        prev = await (await client.get("/api/log?previous=1")).json()
        assert prev["lines"] == ["old run"]
    run(srv, body)
    assert path.exists()


def test_addons_are_listed_and_a_wrong_request_is_refused(tmp_path, monkeypatch):
    from core import addons
    monkeypatch.setattr(addons, "ADDONS_FILE" if hasattr(addons, "ADDONS_FILE") else "config", getattr(addons, "config"), raising=False)
    srv = make(tmp_path)

    async def body(client):
        got = await (await client.get("/api/addons")).json()
        assert "addons" in got and "restart_needed" in got
        bad = await client.post("/api/addons", json={"id": "nope", "enabled": True})
        assert bad.status == 400
        worse = await client.post("/api/addons", json={"id": 3})
        assert worse.status == 400
    run(srv, body)


def test_a_switched_on_addon_that_is_missing_is_installed_at_start(tmp_path, monkeypatch):
    from core import addons
    fake = {"id": "fake", "title": "Fake", "hint": "", "requires": ("nothing",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    skipped = {"id": "done", "title": "Done", "hint": "", "requires": (), "modules": ("os",), "offered": lambda: True}
    broke = {"id": "broke", "title": "Broke", "hint": "", "requires": ("x",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    monkeypatch.setattr(addons, "ADDONS", [fake, skipped, broke])
    monkeypatch.setattr(addons, "_BY_ID", {a["id"]: a for a in (fake, skipped, broke)})
    monkeypatch.setattr(addons, "_read", lambda: {"wanted": ["fake", "done", "broke"], "failed": {"broke": "it failed before"}})
    server = make(tmp_path / "srv")
    started = []
    monkeypatch.setattr(server, "_install_addon", started.append)
    assert server.install_wanted_addons() == ["fake"] and started == ["fake"]      # a failed one waits for its switch to be flipped again


def test_a_model_file_is_told_by_its_header_not_its_folder(tmp_path):
    import struct
    import json
    from pathlib import Path
    from backend import identify

    def write(name, tensors):
        head = {k: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]} for k, shape in tensors.items()}
        raw = json.dumps(head).encode()
        path = tmp_path / name
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)
        return path
    sd15 = write("sd.safetensors", {"model.diffusion_model.input_blocks.0.0.weight": [1], "first_stage_model.decoder.conv_in.weight": [1], "cond_stage_model.transformer.x": [1]})
    assert identify.fits(sd15, "checkpoint") == ["sd15:denoiser"]
    other = write("other.safetensors", {"some.weight": [1]})
    assert identify.fits(other, "checkpoint") == [] and identify.fits(other, "text_encoder") == []
    te = write("te.safetensors", {"model.embed_tokens.weight": [1]})
    assert identify.fits(te, "text_encoder") == ["h3:text_encoder", "h3_image:text_encoder"]
    block = {"decoder.transformer_blocks.0.scale1": [4]}
    assert identify.fits(write("video.safetensors", {**block, "decoder.proj_out.weight": [3072, 8]}), "vae") == ["h3:video_vae"]
    assert identify.fits(write("image.safetensors", {**block, "decoder.proj_out.weight": [768, 8]}), "vae") == ["h3_image:video_vae"]
    assert identify.fits(write("sol.safetensors", {"blocks.0.scale1": [4], "x_embedder.weight": [8, 24]}), "vae") == ["h3:video_vae"]
    assert identify.fits(Path(tmp_path / "missing.safetensors"), "vae") is None            # unreadable: not told, not refused


def test_readiness_rows_are_real_checks():
    from backend import readiness
    rows = readiness.collect()
    assert rows and all(r["level"] in ("ok", "warn", "fail") and r["text"] for r in rows)
    assert any("torch" in r["text"] for r in rows)


def test_the_readiness_row_of_ffmpeg_names_its_version_and_nothing_cut_off(monkeypatch):
    from backend import readiness
    monkeypatch.setattr(readiness.shutil, "which", lambda name: "/bin/ffmpeg")
    monkeypatch.setattr(readiness, "_encode_test", lambda *a: (True, ""))
    monkeypatch.setattr(readiness, "_run", lambda *a, **k: (0, "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers\nbuilt with gcc"))
    assert readiness.collect()[0]["text"] == "ffmpeg version 6.1.1-3ubuntu5"


def test_a_client_side_module_with_no_server_part_is_left_out_without_a_warning(caplog):
    import logging
    from backend import modules
    with caplog.at_level(logging.WARNING):
        modules.module_routes()
    assert not [r for r in caplog.records if "continuity" in r.getMessage()]


def test_a_finished_install_waits_for_user_restart_even_when_this_process_cannot_see_the_package_yet(tmp_path, monkeypatch):
    import time
    from core import addons, update
    fake = {"id": "fake", "title": "Fake", "hint": "", "requires": ("nothing",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    monkeypatch.setattr(addons, "_BY_ID", {"fake": fake})
    monkeypatch.setattr(addons, "listing", lambda: [{"id": "fake", "state": "pending"}])
    monkeypatch.setattr(update, "install_lines", lambda *a, **k: {"ran": True, "ok": True, "changed": ["x"]})
    server = make(tmp_path / "srv")
    restarts = []
    server.restart_fn = lambda: restarts.append(1)
    monkeypatch.setattr(server, "_busy_now", lambda: {"running": 0, "waiting": 0})
    server._install_addon("fake")
    for _ in range(100):
        if not server.installing:
            break
        time.sleep(0.05)
    assert not restarts and server.addon_restart and server.maint["phase"] == "idle"
    assert server.addons_view() == [{"id": "fake", "state": "restart_required", "installing": False}]


def _fake_addon(monkeypatch):
    from core import addons
    fake = {"id": "fake", "title": "Fake Add-on", "hint": "", "requires": ("nothing",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    monkeypatch.setattr(addons, "ADDONS", [fake])
    monkeypatch.setattr(addons, "_BY_ID", {"fake": fake})
    monkeypatch.setattr(addons, "_present", lambda a: False)
    monkeypatch.setattr(addons, "_write", lambda *a, **k: None)
    return fake


def _wait(test, limit=5.0):
    import time
    end = time.time() + limit
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


def test_an_install_blocks_new_jobs_while_running_then_returns_control_and_offers_restart(tmp_path, monkeypatch):
    import threading
    from core import update
    _fake_addon(monkeypatch)
    gate = threading.Event()

    def install(lines, upgrade=(), on_line=None, **k):
        on_line("Collecting nvidia-vfx")
        gate.wait(5)
        return {"ran": True, "ok": True, "changed": ["x"]}
    monkeypatch.setattr(update, "install_lines", install)
    server = make(tmp_path / "srv")
    restarts = []
    server.restart_fn = lambda: restarts.append(1)
    busy = {"running": 1, "waiting": 0}
    monkeypatch.setattr(server, "_busy_now", lambda: dict(busy))
    server._install_addon("fake")
    assert _wait(lambda: server.maint["detail"] == "Collecting nvidia-vfx")
    try:
        assert server.maint["phase"] == "installing" and server.maint["what"] == ["Fake Add-on"]
        assert "Installing Fake Add-on" in server.queue.paused
    finally:
        gate.set()
    assert _wait(lambda: server.maint["phase"] == "idle")
    assert server.addon_restart
    assert server.queue.paused == "" and restarts == []
    busy["running"] = 0
    assert restarts == []


def test_a_failed_install_gives_the_queue_back_and_says_why(tmp_path, monkeypatch):
    from core import update
    _fake_addon(monkeypatch)
    monkeypatch.setattr(update, "install_lines", lambda *a, **k: {"ran": True, "ok": False, "detail": "no matching distribution"})
    server = make(tmp_path / "srv")
    server._install_addon("fake")
    assert _wait(lambda: server.maint["phase"] == "failed")
    assert server.queue.paused == "" and "no matching distribution" in server.maint["error"]
    assert not server.addon_restart


def test_a_completed_install_allows_jobs_even_if_the_server_cannot_restart_itself(tmp_path, monkeypatch):
    from core import update
    _fake_addon(monkeypatch)
    monkeypatch.setattr(update, "install_lines", lambda *a, **k: {"ran": True, "ok": True, "changed": ["x"]})
    server = make(tmp_path / "srv")
    server._install_addon("fake")
    assert _wait(lambda: server.addon_restart and server.maint["phase"] == "idle")
    assert server.queue.paused == ""

    async def body(client):
        response = await client.post("/api/restart", json={"mode": "keep"})
        assert response.status == 409
        assert "can restart itself" in (await response.json())["error"]
        assert server.addon_restart and server.queue.paused == ""

    run(server, body)


def test_health_carries_the_maintenance_state(tmp_path):
    server = make(tmp_path / "srv")

    async def go():
        async with TestClient(TestServer(server.app())) as client:
            return await (await client.get("/api/health")).json()
    state = asyncio.run(go())
    assert state["maintenance"]["phase"] == "idle" and state["addon_restart"] is False


def test_compat_rows_name_a_package_that_does_not_load(monkeypatch):
    from backend import readiness
    monkeypatch.setattr(readiness, "COMPILED_IMPORTS", ("json",))
    monkeypatch.setattr(readiness, "_import_probe", lambda name: (False, "undefined symbol: _ZN3c10"))
    rows = readiness.compat_rows()
    assert any(r["level"] == "fail" and "json" in r["text"] and "undefined symbol" in r["text"] for r in rows)


def test_two_installs_never_run_pip_at_once_and_wait_for_both_before_the_prompt(tmp_path, monkeypatch):
    import threading
    from core import addons, update
    one = {"id": "one", "title": "One", "hint": "", "requires": ("a",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    two = {"id": "two", "title": "Two", "hint": "", "requires": ("b",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    monkeypatch.setattr(addons, "_BY_ID", {"one": one, "two": two})
    monkeypatch.setattr(addons, "_present", lambda a: False)
    monkeypatch.setattr(addons, "_write", lambda *a, **k: None)
    active, worst, gate = [], [0], threading.Event()

    def install(lines, upgrade=(), on_line=None, **k):
        active.append(lines)
        worst[0] = max(worst[0], len(active))
        gate.wait(0.2)
        active.pop()
        return {"ran": True, "ok": True, "changed": ["x"]}
    monkeypatch.setattr(update, "install_lines", install)
    server = make(tmp_path / "srv")
    restarts = []
    server.restart_fn = lambda: restarts.append(1)
    monkeypatch.setattr(server, "_busy_now", lambda: {"running": 0, "waiting": 0})
    server._install_addon("one")
    server._install_addon("two")
    assert _wait(lambda: not server.installing, limit=10)
    assert worst[0] == 1, "pip ran two installs at the same time"
    assert restarts == [] and server.addon_restart and server.maint["phase"] == "idle"


def test_mixed_addon_results_report_failure_and_still_offer_restart(tmp_path, monkeypatch):
    import threading
    from core import addons, update
    one = {"id": "one", "title": "One", "hint": "", "requires": ("good",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    two = {"id": "two", "title": "Two", "hint": "", "requires": ("bad",), "modules": ("no_such_module_xyz",), "offered": lambda: True}
    monkeypatch.setattr(addons, "_BY_ID", {"one": one, "two": two})
    monkeypatch.setattr(addons, "_present", lambda a: False)
    monkeypatch.setattr(addons, "_write", lambda *a, **k: None)
    entered = threading.Event()
    release = threading.Event()
    def install(lines, **k):
        if lines == ("good",):
            entered.set()
            release.wait(5)
            return {"ran": True, "ok": True}
        return {"ran": True, "ok": False, "detail": "install failed"}
    monkeypatch.setattr(update, "install_lines", install)
    server = make(tmp_path / "srv")
    restarts = []
    server.restart_fn = lambda: restarts.append(1)
    server._install_addon("one")
    assert entered.wait(2)
    server._install_addon("two")
    release.set()

    assert _wait(lambda: not server.installing)
    assert server.maint["phase"] == "failed"
    assert "Two could not be installed" in server.maint["error"]
    assert server.addon_restart and server.queue.paused == "" and restarts == []


def test_a_restarted_backend_can_take_the_port_while_the_old_connections_linger():
    """A backend that updated itself from an older server (no control process) restarts in place; the connections the old process closed sit in
    TIME_WAIT on its port for a minute, and a plain bind then says "in use" until the wait for the port gave up and the backend ended."""
    import socket
    import time
    from backend.__main__ import _hold_port
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen()
    port = server.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    served, _ = server.accept()
    served.close()                       # the server side closes first: the port now has a connection in TIME_WAIT
    client.close()
    server.close()
    plain = socket.socket()
    try:
        try:
            plain.bind(("127.0.0.1", port))
            lingering = False
        except OSError:
            lingering = True             # what the old wait ran into (only where the system keeps TIME_WAIT sockets this way)
    finally:
        plain.close()
    began = time.monotonic()
    _hold_port("127.0.0.1", port)
    assert time.monotonic() - began < 3, f"waited for the port ({'lingering' if lingering else 'free'})"


def test_every_weight_format_is_offered_on_any_card(tmp_path):
    """A card without the fast kernels still gets the format (on the plain path, with a note), never a refusal. The list is what the model families declare."""
    from backend.runner import model_families
    server = make(tmp_path)
    server.runner.families = model_families()

    async def body(client):
        caps = await (await client.get("/api/capabilities")).json()
        return caps["providers"]["weights"]

    offered = run(server, body)
    assert offered[0] == "stored"
    assert {"mxfp8", "fp8_fast", "fp8_rot", "fp8_rot_fp4", "int8_fp4"} <= set(offered)
    assert set(offered) == {"stored"} | {w for decl, _p in server.runner.families.values() for w in decl.weights}


def test_a_client_side_module_with_no_server_part_is_not_a_warning(caplog):
    import logging
    from backend import modules
    caplog.set_level(logging.WARNING)
    modules.module_routes()
    assert not [r for r in caplog.records if "routes left out" in r.getMessage() and "No module named" in r.getMessage()]


def test_pip_check_names_the_conflict_not_a_warning_beside_it():
    from backend import readiness
    code = "import sys; sys.stderr.write('WARNING: leftover folder'); print('a 1 has requirement b==2'); sys.exit(1)"
    assert readiness._run([sys.executable, "-c", code], 20, "stdout") == (1, "a 1 has requirement b==2")
    assert readiness._run([sys.executable, "-c", code])[1] == "WARNING: leftover folder"

def test_the_kept_files_are_counted_and_emptied_only_when_nothing_runs(tmp_path):
    import threading as th
    gate = th.Event()

    class Slow(FakeRunner):
        def __call__(self, job, control):
            while not gate.is_set():
                time.sleep(0.01)
            return super().__call__(job, control)

    server = make(tmp_path)
    server.runner = server.queue.runner = Slow(server.assets)
    kept = server.assets.put(b"a result")

    async def body(c):
        assert await (await c.get("/api/storage")).json() == {"files": 1, "bytes": 8}
        job = (await (await c.post("/api/jobs", json=manifest())).json())["job"]
        await until(c, job["id"], "running")
        r = await c.post("/api/storage/clean")
        assert r.status == 409 and server.assets.has(kept)
        assert not server.queue.paused                          # a refusal does not leave the queue shut
        gate.set()
        await until(c, job["id"], "done")
        r = await (await c.post("/api/storage/clean")).json()
        assert r["removed"] == 2 and r["files"] == 0 and not server.assets.has(kept)
        assert (await c.post("/api/jobs", json=manifest(9))).status in (200, 201, 202)      # and it works on
        assert server.assets.has(server.assets.put(b"later"))

    run(server, body)


def test_only_the_results_the_app_has_go_with_an_update_or_a_restart(tmp_path):
    server = make(tmp_path)
    server.restart_fn = lambda mode: None
    here, away, sent = (server.assets.put(x) for x in (b"on the computer", b"never arrived", b"a picture sent up"))

    async def body(c):
        assert (await c.post("/api/storage/clean", json={"done_with": "all"})).status == 400
        assert (await (await c.post("/api/storage/clean", json={"done_with": []})).json())["files"] == 3, "an empty list is not everything"
        r = await c.post("/api/restart", json={"mode": "keep", "done_with": [here, "../../etc/passwd", 5]})
        assert r.status == 202, await r.text()
        assert not server.assets.has(here) and server.assets.has(away) and server.assets.has(sent)

    run(server, body)


def test_a_stop_takes_the_results_the_app_has_too(tmp_path, monkeypatch):
    server = make(tmp_path)
    monkeypatch.setattr(server, "_do_stop", lambda: None)
    here, away = (server.assets.put(x) for x in (b"on the computer", b"never arrived"))

    async def body(c):
        assert (await c.post("/api/stop", json={"done_with": [here]})).status == 202
        assert not server.assets.has(here) and server.assets.has(away)

    run(server, body)


@pytest.mark.parametrize("mode", ["clean", None])
def test_update_and_clean_empties_temp_and_lets_go_of_results_and_a_plain_update_keeps_all(tmp_path, monkeypatch, mode):
    from backend import app as backend_app
    server = make(tmp_path / "srv")
    server.restart_fn = lambda: None
    monkeypatch.setattr(server, "_do_restart", lambda: None)
    monkeypatch.setattr(backend_app, "move_code", lambda *a: {"moved": True})
    here, away = (server.assets.put(x) for x in (b"on the computer", b"never arrived"))
    left = server.assets.temp / "in-between.part"
    left.write_bytes(b"x")

    async def body(c):
        ask = {"branch": "milestone", **({"mode": mode, "done_with": [here]} if mode else {})}
        assert (await c.post("/api/update", json=ask)).status == 202
        assert left.exists() is server.assets.has(here) is (mode is None) and server.assets.has(away)

    run(server, body)


def test_the_video_encoding_check_names_the_missing_driver_library(monkeypatch):
    from backend import readiness
    monkeypatch.setattr(readiness.shutil, "which", lambda name: "/bin/ffmpeg")
    monkeypatch.setattr(readiness, "_run", lambda *a, **k: (0, "ffmpeg version 6 Copyright"))
    monkeypatch.setattr(readiness, "_encode_test", lambda exe, encoder, *o: (encoder != "h264_nvenc", "Cannot load the encoder"))
    monkeypatch.setattr(readiness, "_gpu_library_missing", lambda: "libnvidia-encode.so.1")
    assert [r["level"] for r in readiness.encoding_rows(gpu=False)] == ["ok", "ok", "ok", "ok"]
    row = readiness._gpu_encoder_rows()[0]
    assert row["level"] == "warn" and "libnvidia-encode.so.1 is missing" in row["text"]


def test_the_encoder_library_is_taken_from_the_drivers_own_installer_and_removed_if_blocked(tmp_path, monkeypatch):
    from backend import encoder_fix, readiness
    libs = tmp_path / "libs"
    libs.mkdir()
    monkeypatch.setattr(encoder_fix, "driver_version", lambda: "580.95.05")
    monkeypatch.setattr(encoder_fix, "_library_folder", lambda: libs)
    monkeypatch.setattr(encoder_fix, "_download", lambda version, dest: dest.write_bytes(b"run"))
    monkeypatch.setattr(encoder_fix.shutil, "which", lambda name: "/bin/ffmpeg")

    def run(cmd, timeout=900):
        if cmd[0] == "sh":
            out = Path(cmd[-1])
            out.mkdir()
            (out / "libnvidia-encode.so.580.95.05").write_bytes(b"lib")
            (out / "libnvcuvid.so.580.95.05").write_bytes(b"dec")

    monkeypatch.setattr(encoder_fix, "_run", run)
    monkeypatch.setattr(readiness, "_encode_test", lambda *a: (True, ""))
    monkeypatch.setattr(encoder_fix, "_load_error", lambda: "" if (libs / "libnvcuvid.so.1").exists() else "libnvcuvid.so.1: cannot open")
    encoder_fix.install_encoder_library()
    assert (libs / "libnvcuvid.so.1").read_bytes() == b"dec"
    assert (libs / "libnvidia-encode.so.1").read_bytes() == b"lib"
    for f in libs.iterdir():
        f.unlink()
    monkeypatch.setattr(readiness, "_encode_test", lambda *a: (False, "blocked"))
    with pytest.raises(RuntimeError, match="host blocks it"):
        encoder_fix.install_encoder_library()
    assert list(libs.iterdir()) == []
    (libs / "libnvcuvid.so.1").write_bytes(b"the host's")          # a library the host gave is neither replaced nor removed
    monkeypatch.setattr(encoder_fix, "_load_error", lambda: "undefined symbol")
    with pytest.raises(RuntimeError, match="does not load here.*undefined symbol"):
        encoder_fix.install_encoder_library()
    assert [p.name for p in libs.iterdir()] == ["libnvcuvid.so.1"] and (libs / "libnvcuvid.so.1").read_bytes() == b"the host's"
    monkeypatch.setattr(encoder_fix, "can_fix", lambda what: True)
    assert readiness._row("warn", "t", "nvenc")["fix"] == "nvenc" and "fix" not in readiness._row("warn", "t")
