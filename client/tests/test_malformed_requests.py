"""Requests of the wrong shape get a clear 400, never a server error."""
import asyncio
import types

import pytest
from aiohttp.test_utils import TestClient, TestServer

from client import web


def make(tmp_path):
    backend = web.Backend(tmp_path / "state", tmp_path / "state" / "i.json", finder=lambda *a, **k: types.SimpleNamespace(session=None, how="", tried=[]))
    backend.search = lambda: None
    backend.look_here = lambda: None
    return web.build_app(backend, tmp_path / "cache")


@pytest.mark.parametrize("path,body", [
    ("/fun/api/pipeline", []),
    ("/fun/api/pipeline", {"inputs": 5}),
    ("/fun/api/backend", []),
    ("/fun/api/backend", {"kind": "ssh", "host": "h", "port": [1]}),
])
def test_a_request_of_the_wrong_shape_is_refused_with_a_4xx(tmp_path, path, body):
    async def go():
        async with TestClient(TestServer(make(tmp_path))) as tc:
            return (await tc.post(path, json=body)).status
    assert 400 <= asyncio.run(go()) < 500


@pytest.mark.parametrize("address,says", [("hello", "That is not a link to a backend"), ("http://127.0.0.1:9", "Nothing answers at that address and port")])
def test_a_link_that_cannot_work_is_refused_in_plain_words(tmp_path, address, says):
    async def go():
        async with TestClient(TestServer(make(tmp_path))) as tc:
            answer = await tc.post("/fun/api/backend", json={"kind": "url", "address": address})
            return answer.status, (await answer.json())["error"]
    status, error = asyncio.run(go())
    assert status == 400 and error.startswith(says)


def test_what_is_known_about_the_backend_is_told_without_waiting_for_it(tmp_path):
    asked = []

    async def go():
        backend = web.Backend(tmp_path / "state", tmp_path / "state" / "i.json", finder=lambda *a, **k: types.SimpleNamespace(session=None, how="", tried=[]))
        backend.search = lambda: None
        app = web.build_app(backend, tmp_path / "cache")
        async with TestClient(TestServer(app)) as tc:
            backend.phase = "connected"
            backend.session = types.SimpleNamespace(conn=types.SimpleNamespace(health=lambda: asked.append(1)), mode="remote", close=lambda: None)
            return (await (await tc.get("/fun/api/backend?known=1")).json())["phase"]
    assert asyncio.run(go()) == "connected" and not asked
