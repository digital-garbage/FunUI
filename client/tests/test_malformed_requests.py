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
