"""Every address the page calls is served by the app, with the method the page uses; what the app hands on is served by the backend."""

import asyncio
import re
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")

API = Path(__file__).resolve().parents[2] / "app" / "ui" / "shell" / "api.js"
CALL = re.compile(r'\bcall\("(GET|POST|PUT|PATCH|DELETE)", (?:"([^"]+)"|`((?:[^`$]|\$\{(?:[^{}`]|`[^`]*`)*\})+)`)')


def _addresses():
    text = API.read_text(encoding="utf-8")
    train = re.search(r'const TRAIN = "([^"]+)"', text)[1]
    for method, plain, built in CALL.findall(text):
        path = (plain or built).split("?")[0].split("${include")[0]
        path = re.sub(r"\$\{(?:[^{}`]|`[^`]*`)*\}", lambda m: train if m[0] == "${TRAIN}" else "x" if "encodeURIComponent" in m[0] or m[0] == "${action}" else "", path)
        yield method, "/fun" + re.sub(r"\$\{(known|fresh).*", "", path)


def test_every_address_the_page_calls_is_served(tmp_path):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from aiohttp import web as aiohttp_web
    from aiohttp.test_utils import make_mocked_request
    from backend import clip_tools, modules as backend_modules, system_routes
    from backend.training import routes as train_routes
    from client import web

    async def missing():
        app = web.build_app(web.Backend(tmp_path / "state", tmp_path / "none.json"), tmp_path / "cache")
        app.freeze()
        behind = aiohttp_web.Application()
        for method, path, handler in backend_modules.module_routes() + clip_tools.routes(SimpleNamespace()) + system_routes.routes() + train_routes.routes(SimpleNamespace()):
            behind.router.add_route(method, path, handler)
        behind.freeze()
        out = []
        for method, path in found:
            if path == "/fun/api/git/x":
                continue                                       # the action is a word of its own: each is checked below
            info = await app.router.resolve(make_mocked_request(method, path))
            if info.http_exception is not None:
                out.append((method, path, info.http_exception.status))
            elif info.handler.__name__ == "_module_call":                  # handed on as it is: a feature's own calls are answered on the backend
                info = await behind.router.resolve(make_mocked_request(method, path.removeprefix("/fun")))
                if info.http_exception is not None:
                    out.append(("backend", method, path, info.http_exception.status))
        for action in re.findall(r'\bgit\("(\w+)"', "".join(f.read_text(encoding="utf-8") for f in API.parents[1].rglob("*.js") if "test" not in f.name)):
            if (await app.router.resolve(make_mocked_request("POST", f"/fun/api/git/{action}"))).http_exception is not None:
                out.append(("POST", action))
        return out
    found = list(_addresses())
    assert len(found) > 120
    assert asyncio.run(missing()) == []
