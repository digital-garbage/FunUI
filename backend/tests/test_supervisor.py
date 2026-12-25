import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from aiohttp import ClientSession, web

from backend.supervisor import Supervisor, free_port

FAKE = str(Path(__file__).with_name("fake_worker.py"))


@pytest.fixture
def front(tmp_path):
    made = []

    async def start(mode="ok"):
        sup = Supervisor(tmp_path, "127.0.0.1", free_port(), [], worker_cmd=[sys.executable, FAKE], worker_port=0)
        sup.worker_cmd = [sys.executable, FAKE]
        orig = sup.command
        sup.command = lambda: orig() + [mode]
        runner = web.AppRunner(sup.app())
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", sup.public_port).start()
        made.append((sup, runner))
        return sup, f"http://127.0.0.1:{sup.public_port}"

    yield start
    async def stop():
        for sup, runner in made:
            await runner.cleanup()
    asyncio.run(stop())


async def until_up(base, seconds=15):
    async with ClientSession() as s:
        for _ in range(int(seconds * 10)):
            try:
                async with s.get(base + "/api/health") as r:
                    if r.status == 200:
                        return await r.json()
            except OSError:
                pass
            await asyncio.sleep(0.1)
    raise AssertionError("worker never came up")


def test_passes_requests_bodies_and_big_files(front):
    async def go():
        sup, base = await front()
        await until_up(base)
        async with ClientSession() as s:
            async with s.get(base + "/api/big") as r:
                assert len(await r.read()) == 1 << 20
            async with s.post(base + "/api/echo", data=b"a" * 300000) as r:
                assert (await r.json())["got"] == 300000
            async with s.get(base + "/api/health", headers={"Origin": "http://127.0.0.1:1"}) as r:
                said = await r.json()
                assert said["origin"] == "http://127.0.0.1:1" and said["fwd"] == ""      # from this machine: nothing added
            async with s.get(base + "/nothing/here") as r:
                assert r.status == 404
        sup.kill()
    asyncio.run(go())


def test_websocket_passes_both_ways(front):
    async def go():
        sup, base = await front()
        await until_up(base)
        async with ClientSession() as s:
            async with s.ws_connect(base + "/api/events") as ws:
                assert (await ws.receive_str()) == "hello"
                await ws.send_str("hi")
                assert (await ws.receive_str()) == "echo hi"
        sup.kill()
    asyncio.run(go())


def test_busy_worker_still_answers_health_and_refuses_pass_through(front):
    async def go():
        sup, base = await front()
        await until_up(base)
        async with ClientSession() as s:
            async with s.post(base + "/api/stop", json={}) as r:
                assert r.status == 409                                   # the worker's own refusal is passed on
        sup.kill()
    asyncio.run(go())


def test_hung_worker_is_replaced_on_restart_with_drop(front, monkeypatch):
    import backend.supervisor as sv
    monkeypatch.setattr(sv, "ASK_SECONDS", 1.0)
    monkeypatch.setattr(sv, "HEALTH_SECONDS", 1.0)

    async def go():
        sup, base = await front("hang")
        for _ in range(100):
            if sup.proc is not None:
                break
            await asyncio.sleep(0.1)
        sup.last_health = {"boot": "b0"}
        async with ClientSession() as s:
            for _ in range(50):                                         # the worker is up but never answers
                await asyncio.sleep(0.1)
            async with s.get(base + "/api/health") as r:
                said = await r.json()
                assert r.status == 200 and said["unresponsive"] is True and said["boot"] == "b0"
            old = sup.proc.pid
            async with s.post(base + "/api/restart", json={"mode": "keep"}) as r:
                assert r.status == 504                                   # nothing dropped without being asked
            leftover = sup.root / "temp" / "job.part"
            leftover.parent.mkdir(parents=True, exist_ok=True)
            leftover.write_bytes(b"x")
            jobs = sup.root / "state" / "jobs"
            jobs.mkdir(parents=True, exist_ok=True)
            for name in ("queued", "running", "done"):
                (jobs / f"{name}.json").write_text(json.dumps({"id": name, "state": name}))
            from backend.assets import Assets
            here, away = (Assets(sup.root).put(x) for x in (b"on the computer", b"never arrived"))
            async with s.post(base + "/api/restart", json={"mode": "clean", "drop_queue": True, "done_with": [here]}) as r:
                said = await r.json()
                assert not Assets(sup.root).has(here) and Assets(sup.root).has(away)
                assert r.status == 202 and said["forced"] is True and said["cleaned"] == 1
            assert [json.loads((jobs / f"{n}.json").read_text())["state"] for n in ("queued", "running", "done")] == ["cancelled", "cancelled", "done"]
            assert not leftover.exists()                                 # a forced "clean" empties temp like a normal one
            for _ in range(100):                                        # a new worker took its place
                if sup.proc.pid != old and sup.proc.poll() is None:
                    break
                await asyncio.sleep(0.1)
            assert sup.proc.pid != old
        sup.exiting = True
        sup.kill()
    asyncio.run(go())


def test_down_worker_gives_503_and_peers_are_named():
    sup = Supervisor(Path("."), "127.0.0.1", 0, [], worker_cmd=[sys.executable, "-c", "pass"])

    class Req:
        secure = False
        remote = "203.0.113.5"
        headers = {"Host": "x.example", "Origin": "https://x.example", "Cookie": "a=b"}
    out = sup.forward_headers(Req())
    assert out["X-Forwarded-For"] == "203.0.113.5" and out["Host"] == "x.example" and out["Origin"] == "https://x.example"
    Req.remote = "127.0.0.1"
    assert "X-Forwarded-For" not in sup.forward_headers(Req())
    Req.secure = True                                   # through the https door, from a gateway on this machine: still another machine
    assert sup.forward_headers(Req())["X-Forwarded-For"] == "127.0.0.1"


def test_a_slow_update_is_waited_for_not_cut_off_like_a_hung_worker(front, monkeypatch):
    """An update is git and pip: it takes longer than the few seconds a stop or restart is given. The worker is answering health the whole
    time, so the control process waits for it instead of calling it hung (the old way ended it halfway through the install)."""
    import backend.supervisor as sv
    monkeypatch.setattr(sv, "ASK_SECONDS", 1.0)
    monkeypatch.setenv("FAKE_UPDATE_SECONDS", "2.5")

    async def go():
        sup, base = await front()
        await until_up(base)
        sup.stop_loop = lambda: None
        async with ClientSession() as s:
            async with s.post(base + "/api/update", json={"branch": "milestone", "commit": "abc123", "drop_queue": True}) as r:
                said = await r.json()
                assert r.status == 202 and said["moved"] is True and "forced" not in said      # the worker's own answer, not the control process's
            for _ in range(100):                                                              # and the whole server starts again on the new code
                if sup.renew:
                    break
                await asyncio.sleep(0.1)
            assert sup.renew is True
        sup.exiting = True
        sup.kill()
    asyncio.run(go())


def test_a_forced_update_keeps_the_worker_down_until_the_code_has_moved(front, monkeypatch):
    """When the worker really is hung, the control process ends it and moves the code itself. A worker started again halfway through
    the move would run half old, half new files, so none is started until the move is over."""
    import time
    import backend.supervisor as sv
    import backend.codemove as cm
    monkeypatch.setattr(sv, "ASK_SECONDS", 1.0)
    monkeypatch.setattr(sv, "HEALTH_SECONDS", 1.0)
    seen = {}

    def slow_move(branch, commit):
        time.sleep(4.0)                                      # longer than the pause before a worker is started again
        seen["worker_alive_at_the_end"] = seen["sup"].proc.poll() is None
        return {"branch": branch, "before": "a", "after": "b", "moved": True}
    monkeypatch.setattr(cm, "move_code", slow_move)

    async def go():
        sup, base = await front("hang")
        seen["sup"] = sup
        for _ in range(100):
            if sup.proc is not None:
                break
            await asyncio.sleep(0.1)
        sup.last_health = {"boot": "b0"}
        await asyncio.sleep(1.5)
        old = sup.proc.pid
        async with ClientSession() as s:
            from backend.assets import Assets
            left = Assets(sup.root).temp / "in-between.part"
            left.write_bytes(b"x")
            async with s.post(base + "/api/update", json={"branch": "milestone", "drop_queue": True, "mode": "clean"}) as r:
                assert r.status == 202 and (await r.json())["forced"] is True
            assert not left.exists()
        assert seen["worker_alive_at_the_end"] is False, "a worker was started before the code finished moving"
        for _ in range(100):                                 # and once the move is over a new worker comes up
            if sup.proc.pid != old and sup.proc.poll() is None:
                break
            await asyncio.sleep(0.1)
        assert sup.proc.pid != old
        sup.exiting = True
        sup.kill()
    asyncio.run(go())


def test_an_update_that_moved_the_code_starts_the_control_process_again(front, monkeypatch):
    """The worker starts on the new code by itself; the control process (the port, the direct door, the log) must too, or what it
    runs stays old until the machine restarts."""
    import backend.supervisor as sv

    async def go():
        sup, base = await front()
        await until_up(base)
        stopped = []
        sup.stop_loop = lambda: stopped.append(True)
        old = sup.proc
        monkeypatch.setattr(sv, "code_mark", lambda: (("supervisor.py", 1, 2),))      # the update moved the files
        old.kill()
        for _ in range(100):
            if stopped:
                break
            await asyncio.sleep(0.1)
        assert stopped and sup.renew is True
        assert sup.proc is old, "no worker is started on the old control process"
        sup.kill()
    asyncio.run(go())


def test_a_worker_that_leaves_without_an_update_is_simply_started_again(front):
    async def go():
        sup, base = await front()
        await until_up(base)
        old = sup.proc
        old.kill()
        for _ in range(100):
            if sup.proc is not old and sup.proc.poll() is None:
                break
            await asyncio.sleep(0.1)
        assert sup.proc is not old and sup.renew is False
        sup.exiting = True
        sup.kill()
    asyncio.run(go())


def test_a_worker_that_leaves_has_its_llama_servers_ended(front, monkeypatch):
    """A killed or crashed worker cannot end the enhancer's llama-server itself; the control process does, before a new worker starts."""
    import backend.supervisor as sv
    calls = []
    monkeypatch.setattr(sv, "reap_llama", lambda: calls.append(True))

    async def go():
        sup, base = await front()
        await until_up(base)
        old = sup.proc
        old.kill()
        for _ in range(100):
            if sup.proc is not old:
                break
            await asyncio.sleep(0.1)
        assert calls, "leftover llama-servers were not checked for"
        sup.exiting = True
        sup.kill()
    asyncio.run(go())


def test_reap_llama_ends_a_server_whose_worker_is_gone(monkeypatch):
    from engine.modules.prompt_enhancer import prism
    import backend.supervisor as sv
    ended = []
    monkeypatch.setattr(prism, "reap", lambda say=None: ended.append(True) or 1)
    sv.reap_llama()
    assert ended


def test_a_worker_tells_an_older_control_process_from_a_new_one():
    """Restart restarts the whole server: a control process from before that answers 404 (it passes the question on), a new one
    answers itself, and nothing listening means leave it alone."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from backend.__main__ import _old_control

    def serve(status):
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass
        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    old, new = serve(404), serve(200)
    try:
        assert _old_control(old.server_address[1]) is True
        assert _old_control(new.server_address[1]) is False
    finally:
        old.shutdown(); new.shutdown()
    assert _old_control(free_port()) is False


def test_a_run_that_crashes_the_worker_is_named_and_never_ends_the_server(tmp_path, monkeypatch):
    import backend.supervisor as sv
    monkeypatch.setattr(sv, "reap_llama", lambda: None)
    real, jobs = asyncio.sleep, tmp_path / "state" / "jobs"
    jobs.mkdir(parents=True)
    script = ("import json, os, pathlib, signal, sys; d = pathlib.Path(sys.argv[1]); n = len(list(d.glob('*.txt'))); "
              "(d / f'{n}.txt').write_text(os.environ.get('FUNUI_LAST_EXIT', '')); (d / 'a.json').write_text(json.dumps({'id': 'a', 'state': sys.argv[2]})); "
              "sys.exit(0) if n == 8 else os.kill(os.getpid(), signal.SIGSEGV)")

    async def go(state):
        for f in jobs.glob("*"):
            f.unlink()
        sup = Supervisor(tmp_path, "127.0.0.1", 0, [])
        sup.command = lambda: [sys.executable, "-c", script, str(jobs), state]
        sup.stop_loop = lambda: None
        monkeypatch.setattr(asyncio, "sleep", lambda s: real(min(s, 0.02)))
        await sup.keep_worker()
        return len(list(jobs.glob("*.txt")))
    assert asyncio.run(go("running")) == 9                       # every crash was a run's own: the next ones still get their turn
    assert "native code" in (jobs / "1.txt").read_text() and (jobs / "0.txt").read_text() == ""
    assert asyncio.run(go("done")) == 6                          # nothing ran: a server that cannot stay up gives up


@pytest.mark.parametrize("training", [False, True])
def test_a_worker_that_writes_a_training_down_is_given_the_time_for_it(tmp_path, training):
    from backend.training.runbook import RunBook
    book = RunBook(tmp_path / "state" / "train" / "runs")
    if training:
        book.begin("set", "lora", 10, {})
    done, ready = tmp_path / "written", tmp_path / "ready"
    slow = ("import pathlib, signal, sys, time\n"
            "def leave(*_):\n    time.sleep(4)\n    pathlib.Path(sys.argv[1]).touch()\n    sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, leave)\npathlib.Path(sys.argv[2]).touch()\ntime.sleep(60)\n")
    sup = Supervisor(tmp_path, "127.0.0.1", free_port(), [], worker_cmd=[], worker_port=0)
    sup.proc = subprocess.Popen([sys.executable, "-c", slow, str(done), str(ready)])
    while not ready.exists():
        time.sleep(0.05)
    sup.kill()
    assert sup.proc.poll() is not None and done.exists() == training


def test_what_the_control_process_answers_itself_asks_for_the_key_and_refuses_other_sites(front):
    """These never reach the worker, whose own checks would stop them."""
    asks = [("GET", "/api/direct"), ("GET", "/api/log"), ("POST", "/api/restart"), ("POST", "/api/update"), ("POST", "/api/stop")]

    async def go():
        sup, base = await front("hang")
        sup.direct, sup.direct_site = "1.2.3.4:5", object()
        force = lambda *a: pytest.fail("a refused request ended the worker")
        sup.force = force
        async with ClientSession() as s:
            for how, path in asks:
                async with s.request(how, base + path, headers={"Origin": "http://evil.example"}, json={"drop_queue": True}) as r:
                    assert r.status == 403, path
            sup.always_key = True
            for how, path in [*asks, ("GET", "/api/health")]:
                async with s.request(how, base + path, json={"drop_queue": True}) as r:
                    assert r.status == 401 and sup.key not in await r.text(), path
            async with s.get(base + "/api/direct", headers={"Authorization": f"Bearer {sup.key}"}) as r:
                assert (await r.json())["key"] == sup.key
        sup.direct_site = None
        sup.kill()
    asyncio.run(go())


def test_a_second_backend_on_the_same_folder_is_refused_and_names_the_first(tmp_path, monkeypatch):
    from shared import alone
    monkeypatch.setattr(time, "sleep", lambda s: None)
    code = "import sys, time; from pathlib import Path; from shared import alone; print(alone.take(Path(sys.argv[1]), 'backend', '8333'), flush=True); time.sleep(60)"
    first = subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "state")], stdout=subprocess.PIPE, text=True, cwd=Path(__file__).parents[2])
    try:
        assert first.stdout.readline().strip() == "True"
        from backend.__main__ import _hold_folder
        with pytest.raises(SystemExit, match="already runs on this folder.*port 8333"):
            _hold_folder(tmp_path / "state", 8444)
        assert alone.note(tmp_path / "state", "backend") == "8333"
    finally:
        first.kill()
        first.wait()
    _hold_folder(tmp_path / "state", 8444)                 # the lock ends with the process, however it ended
    assert alone.note(tmp_path / "state", "backend") == "8444"


def test_a_folder_that_cannot_hold_a_lock_never_stops_a_start(tmp_path, monkeypatch):
    import errno
    import os
    if os.name == "nt":
        pytest.skip("other call there")
    import fcntl
    from shared import alone

    def no(*a):
        raise OSError(errno.ENOLCK, "no locks here")
    monkeypatch.setattr(fcntl, "flock", no)
    assert alone.take(tmp_path, "backend") is True
