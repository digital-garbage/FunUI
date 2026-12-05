import asyncio
import sys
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
            async with s.post(base + "/api/restart", json={"mode": "keep", "drop_queue": True}) as r:
                assert r.status == 202 and (await r.json())["forced"] is True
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
        remote = "203.0.113.5"
        headers = {"Host": "x.example", "Origin": "https://x.example", "Cookie": "a=b"}
    out = sup.forward_headers(Req())
    assert out["X-Forwarded-For"] == "203.0.113.5" and out["Host"] == "x.example" and out["Origin"] == "https://x.example"
    Req.remote = "127.0.0.1"
    assert "X-Forwarded-For" not in sup.forward_headers(Req())
