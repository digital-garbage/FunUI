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


@pytest.mark.parametrize("path,body,status,words", [
    ("/fun/api/m/training_lora/clips", b"nope", 400, "not valid JSON"),
    ("/fun/api/m/block_influence/clear", b"", 400, "not valid JSON"),
    ("/fun/api/m/training_lora/taggers/remove", b"null", 500, "The Log has the details"),
    ("/fun/api/m/taste/keys/import?name=no%2Fname", b"zip", 400, "A key name starts with a letter"),
])
def test_a_request_that_fails_is_answered_with_a_sentence(tmp_path, path, body, status, words):
    async def go():
        async with TestClient(TestServer(make(tmp_path))) as tc:
            answer = await tc.post(path, data=body, headers={"Content-Type": "application/json"})
            return answer.status, str(await answer.json())
    from core import log
    got, text = asyncio.run(go())
    assert got == status and words in text
    assert any(path.split("?")[0] in str(entry) for entry in log.history()) == (status == 500)


def test_an_answer_that_already_began_is_not_replaced(tmp_path):
    from aiohttp import web as aio
    from shared import answers

    async def go():
        async def half(req):
            out = aio.StreamResponse()
            await out.prepare(req)
            await out.write(b"first")
            raise RuntimeError("later")
        app = aio.Application(middlewares=[answers.middleware()])
        app.on_response_prepare.append(answers.mark_started)
        app.router.add_get("/half", half)
        async with TestClient(TestServer(app)) as tc:
            answer = await tc.get("/half")
            try:
                return await answer.read()
            except Exception:  # noqa: BLE001  cut off, as it should be
                return b"cut"
    assert b"could not" not in asyncio.run(go())


@pytest.mark.parametrize("family", [[], {}, 5, None])
def test_a_model_name_that_is_not_text_is_no_model(family):
    from client import stations
    assert stations.project_of([{"id": "model", "inputs": {"family": family}}], {})["model"].get("family") in (family, None, "")
