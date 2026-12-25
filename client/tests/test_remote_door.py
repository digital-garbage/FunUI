"""Other machines open the app and the backend over https with the link that was printed, and only with it."""

import asyncio
import re

import pytest
from aiohttp import ClientSession, CookieJar, TCPConnector, web

from client import web as cw
from client.tunnel import free_port
from shared import door


def _links(text):
    return re.findall(r"https://\S+", text)


@pytest.fixture
def shown_key(monkeypatch):
    monkeypatch.setattr(door, "shown", lambda key, state: key)          # as on a terminal
    monkeypatch.setattr(door, "own_address", lambda: "127.0.0.1")
    monkeypatch.setattr(door, "internet_address", lambda: "")


def test_the_app_opens_from_another_machine_with_its_link_only(tmp_path, monkeypatch, capsys, shown_key):
    port, outside = free_port(), free_port()
    state = tmp_path / "state"
    state.mkdir()

    async def hello(_req):
        return web.json_response({"ok": True})

    async def go():
        from shared import access
        app = web.Application(middlewares=[cw.who_may(access.load_key(state))])
        app.router.add_get("/fun/", hello)
        app.router.add_get("/fun/api/projects", hello)
        app.router.add_post("/fun/api/projects", hello)
        main = asyncio.ensure_future(cw._run(app, port, state, outside, ""))
        for _ in range(100):
            await asyncio.sleep(0.05)
            said = capsys.readouterr().out
            if said:
                break
        link = _links(said)[0]
        far, near = f"https://127.0.0.1:{outside}", f"http://127.0.0.1:{port}"
        got = {}
        async with ClientSession(connector=TCPConnector(ssl=False), cookie_jar=CookieJar(unsafe=True)) as s:
            async def ask(name, url, method="GET", **k):
                async with s.request(method, url, **k) as r:
                    got[name] = r.status
            await ask("on this machine", near + "/fun/api/projects")
            await ask("no link", far + "/fun/api/projects")
            await ask("calls itself local", far + "/fun/api/projects", headers={"Host": "localhost"})
            await ask("wrong key", far + "/fun/?key=nope")
            await ask("the link", link)
            await ask("after it", far + "/fun/api/projects")
            await ask("its own page", far + "/fun/api/projects", "POST", headers={"Origin": far})
            await ask("another site", far + "/fun/api/projects", "POST", headers={"Origin": "https://evil.example"})
        main.cancel()
        await asyncio.gather(main, return_exceptions=True)
        assert link.startswith(far + "/fun/?key=")
        return got
    assert asyncio.run(go()) == {"on this machine": 200, "no link": 401, "calls itself local": 401, "wrong key": 403, "the link": 200,
                                 "after it": 200, "its own page": 200, "another site": 403}


def test_without_remote_only_this_computer_is_answered():
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        app = web.Application(middlewares=[cw.who_may()])

        async def hello(_req):
            return web.Response(text="ok")
        app.router.add_get("/fun/", hello)
        async with TestClient(TestServer(app)) as c:
            return [(await c.get("/fun/")).status, (await c.get("/fun/", headers={"Host": "app.example"})).status]
    assert asyncio.run(go()) == [200, 403]


def test_a_tunnel_in_front_asks_for_the_key(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    async def go():
        app = web.Application(middlewares=[cw.who_may("k" * 40)])

        async def hello(_req):
            return web.Response(text="ok")
        app.router.add_get("/fun/", hello)
        async with TestClient(TestServer(app)) as c:
            named = {"Host": "name.example"}
            relayed = {"X-Forwarded-For": "203.0.113.5"}          # a gateway that calls this app by its local name
            return [(await c.get("/fun/")).status, (await c.get("/fun/", headers=named)).status, (await c.get("/fun/", headers=relayed)).status,
                    (await c.get("/fun/?key=" + "k" * 40, headers=named, allow_redirects=False)).status]
    assert asyncio.run(go()) == [200, 403, 403, 302]


def test_a_backend_alone_is_reached_by_the_link_it_prints_and_only_that_machine_is_trusted(tmp_path, monkeypatch, capsys, shown_key):
    pytest.importorskip("cryptography")
    from backend.supervisor import Supervisor
    from client import launch
    outside = free_port()

    async def go():
        sup = Supervisor(tmp_path, "127.0.0.1", free_port(), [], remote=outside)

        async def health(request):
            return web.json_response({"backend_version": "t"}) if sup.allowed(request) else web.json_response({}, status=401)
        sup.health = health
        assert await sup.open_direct("127.0.0.1", outside, sup.doors[0][1][0][0])
        sup.tell_links(sup.doors[0][1])
        link = _links(capsys.readouterr().out)[0]
        try:
            session = await asyncio.to_thread(launch.url, link, "", 5.0)
            stranger = re.sub("cert=.*", "cert=" + "0" * 64, link)
            with pytest.raises(RuntimeError, match="not the one the link was made by"):
                await asyncio.to_thread(launch.url, stranger, "", 5.0)
            with pytest.raises(RuntimeError):                     # no fingerprint: the usual authorities decide, and they do not know it
                await asyncio.to_thread(launch.url, link.split("&cert=")[0], "", 0.5)
            with pytest.raises(RuntimeError, match="refused the key"):
                await asyncio.to_thread(launch.url, re.sub("key=[^&]*", "key=nope", link), "", 5.0)
        finally:
            await sup.direct_site.cleanup()
        return session.conn.base
    assert asyncio.run(go()) == f"https://127.0.0.1:{outside}"


def test_the_link_names_the_address_other_machines_can_reach(monkeypatch):
    rental = {"PUBLIC_IPADDR": "1.2.3.4", "VAST_TCP_PORT_6006": "40006", "VAST_TCP_PORT_70000": "41000"}
    monkeypatch.setattr(door, "own_address", lambda: "192.168.1.5")
    monkeypatch.setattr(door, "internet_address", lambda: "8.8.4.4")
    assert door.ways_in(env=rental) == [(6006, [("1.2.3.4:40006", "")]), (41000, [("1.2.3.4:41000", "")])]
    assert door.ways_in(41000, env=rental) == [(41000, [("1.2.3.4:41000", "")])]
    [(here, reached)] = door.ways_in(env={})
    assert here == 8191 and [a for a, _ in reached] == ["192.168.1.5:8191", "8.8.4.4:8191"] and "forwarded" in reached[1][1]
    assert door.ways_in(443, "my.example", {}) == [(443, [("my.example:443", "")])]
    monkeypatch.setattr(door, "own_address", lambda: "8.8.8.8")        # the machine has a public address of its own: no one is asked
    monkeypatch.setattr(door, "internet_address", lambda: pytest.fail("asked"))
    assert door.ways_in(env={}) == [(8191, [("8.8.8.8:8191", "")])]


def test_a_link_in_a_log_file_does_not_hold_the_key(tmp_path):
    assert "secret" not in door.shown("secret", tmp_path)               # the tests' output is not a terminal


@pytest.mark.parametrize("args", [["client"], ["client", "local"], ["client", "ssh"], ["client", "url"], ["backend"]])
def test_help_says_what_every_flag_is_for(args):
    import os
    import subprocess
    import sys
    from pathlib import Path
    said = subprocess.run([sys.executable, "-m", *args, "-h"], capture_output=True, text=True, cwd=Path(__file__).parents[2], env={**os.environ, "COLUMNS": "400"}).stdout
    flags = [line for line in said.splitlines() if re.match(r"  -", line)]
    assert len(flags) >= 2 and all(re.match(r"  (-\S+( \S+)?, )?--?\S+( \S+)?\s{2,}\w", line) for line in flags), said
    assert "--remote" in said or len(args) == 2
