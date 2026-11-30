"""Remote Instance, end to end in one process: a real SSH server (paramiko, password login, port forwarding, a few commands),
a fake remote ComfyUI behind it, and a local server carrying FunUI's forwarding middleware.

The loop is driven by hand (asyncio.run), like test_routes.py: no pytest plugin needed.
"""
import asyncio
import socket
import threading
import time

import pytest

paramiko = pytest.importorskip("paramiko")
pytest.importorskip("aiohttp")
import aiohttp                                  # noqa: E402
from aiohttp import web                         # noqa: E402
from aiohttp.test_utils import TestServer       # noqa: E402

from core import config, media, remote, remote_ssh as ssh  # noqa: E402

P = config.UI_PREFIX


# ---------------------------------------------------------------- a small SSH server

class SshServer(paramiko.ServerInterface):
    """Password login for root/pw, forwarding to anything, and `answer(command)` for exec requests."""

    def __init__(self, answer):
        self.answer = answer
        self.commands = []
        self.pending = {}
        self.channels = []
        self.key = paramiko.RSAKey.generate(2048)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.transports = []
        self.closed = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self.closed:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            t = paramiko.Transport(conn)
            t.add_server_key(self.key)
            self.transports.append(t)
            try:
                t.start_server(server=self)
            except Exception:                   # noqa: BLE001
                continue
            threading.Thread(target=self._channels, args=(t,), daemon=True).start()

    def _channels(self, t):
        while t.is_active():
            chan = t.accept(0.5)
            if chan is None:
                continue
            self.channels.append(chan)                  # kept: a channel nobody holds is closed by the garbage collector
            dest = self.pending.pop(chan.chanid, None)
            if dest:
                threading.Thread(target=self._forward, args=(chan, dest), daemon=True).start()

    def _forward(self, chan, dest):
        try:
            s = socket.create_connection(dest, timeout=5)
        except OSError:
            chan.close()
            return
        threading.Thread(target=ssh._pump, args=(s, chan), daemon=True).start()
        ssh._pump(chan, s)

    def stop(self):
        self.closed = True
        self.sock.close()
        for t in self.transports:
            t.close()

    # paramiko hooks
    def get_allowed_auths(self, username):
        return "password"

    def check_auth_password(self, username, password):
        return paramiko.AUTH_SUCCESSFUL if (username, password) == ("root", "pw") else paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        return paramiko.OPEN_SUCCEEDED

    def check_channel_direct_tcpip_request(self, chanid, origin, destination):
        self.pending[chanid] = destination
        return paramiko.OPEN_SUCCEEDED

    def check_channel_exec_request(self, channel, command):
        cmd = command.decode() if isinstance(command, bytes) else command
        self.commands.append(cmd)

        def go():
            time.sleep(0.05)                    # let paramiko answer the request before the channel is used and closed
            out = self.answer(cmd)
            code, text = out if isinstance(out, tuple) else (0, out)
            channel.sendall(text if isinstance(text, bytes) else text.encode())
            channel.send_exit_status(code)
            channel.close()
        threading.Thread(target=go, daemon=True).start()
        return True


# ---------------------------------------------------------------- the fake remote ComfyUI + FunUI

class FakeRemote:
    def __init__(self, version="9.9.9", commit="abc"):
        self.version, self.commit = version, commit
        self.got = []
        self.media = {}
        self.busy = False

    def app(self):
        r = web.RouteTableDef()

        @r.get("/system_stats")
        async def stats(_):
            return web.json_response({"system": {"comfyui_version": "1", "argv": ["/srv/comfy/main.py"]}, "devices": []})

        @r.get("/queue")
        async def queue(_):
            if getattr(self, "queue_status", 200) != 200:
                return web.json_response({}, status=self.queue_status)
            if getattr(self, "queue_body", None) is not None:
                return web.json_response(self.queue_body)
            return web.json_response({"queue_running": [[0, "p"]] if self.busy else [], "queue_pending": [[1, "q"]] if getattr(self, "waiting", False) else []})

        @r.get(P + "/api/health")
        async def health(_):
            body = {"ok": True}
            if self.version:
                body.update(version=self.version, commit=self.commit)
            return web.json_response(body)

        @r.get(P + "/api/modules")
        async def modules(_):
            return web.json_response({"where": "remote"})

        @r.get(P + "/api/projects")
        async def projects(_):
            return web.json_response({"where": "remote"})

        @r.get(P + "/api/media")
        async def listing(_):
            return web.json_response({"media": [{"id": k} for k in self.media]})

        @r.post(P + "/api/mirror/media")
        async def mirror(req):
            if getattr(self, "mirror_code", 200) != 200:
                return web.json_response({"why": "disk full"}, status=self.mirror_code)
            rd = await req.multipart()
            mid = None
            while (part := await rd.next()) is not None:
                if part.name == "id":
                    mid = (await part.text()).strip()
                else:
                    self.media[mid] = await part.read()
            return web.json_response({"held": True})

        @r.post("/prompt")
        async def prompt(req):
            self.got.append(await req.text())
            return web.json_response({"prompt_id": "p1"})

        @r.get("/ws")
        async def ws(req):
            w = web.WebSocketResponse()
            await w.prepare(req)
            async for m in w:
                await w.send_str("echo:" + m.data)
            return w

        a = web.Application()
        a.add_routes(r)
        return a


def local_app():
    r = web.RouteTableDef()

    @r.get(P + "/api/modules")
    async def modules(_):
        return web.json_response({"where": "local"})

    @r.get(P + "/api/projects")
    async def projects(_):
        return web.json_response({"where": "local"})

    @r.post("/prompt")
    async def prompt(_):
        return web.json_response({"where": "local"})

    remote.register(r, P)
    a = web.Application()
    a.add_routes(r)
    remote.install(a)
    return a


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "CONFIG_FILE", tmp_path / "remote.json")
    monkeypatch.setattr(remote, "HOSTS_FILE", tmp_path / "remote_hosts")
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(remote, "identity", lambda: {"version": "9.9.9", "commit": "abc"})
    remote.drop()
    yield
    remote.drop()


def run(coro):
    return asyncio.run(coro)


async def get_json(url, **kw):
    async with aiohttp.ClientSession() as s:
        async with s.request(kw.pop("method", "GET"), url, **kw) as r:
            return r.status, await r.json()


# ---------------------------------------------------------------- tests

def test_sentences_for_the_common_failures():
    assert "refused the login" in ssh.reason(paramiko.AuthenticationException("x"))
    assert "key file was not found" in ssh.reason(FileNotFoundError())
    assert "does not resolve" in ssh.reason(socket.gaierror())
    assert "Nothing answers" in ssh.reason(ConnectionRefusedError())


def test_local_paths():
    for ok in (P, P + "/", P + "/app/x.js", P + "/api/projects", P + "/api/projects/ab", P + "/api/media/x/file",
               P + "/api/shortcuts/export", P + "/api/prompt/expand", P + "/api/remote/connect", P + "/api/story/split", P + "/api/files"):
        assert remote.is_local(ok), ok
    for other in (P + "/api/modules", P + "/api/pipeline", P + "/api/nodes/search", "/prompt", "/ws", "/view", "/object_info", P + "/api/git/status"):
        assert not remote.is_local(other), other


def test_connect_forwards_remote_calls_and_keeps_local_ones_here():
    fake = FakeRemote()

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            # before connecting: everything is answered here
            assert (await get_json(base + P + "/api/modules"))[1] == {"where": "local"}
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            _s, snap = await get_json(base + P + "/api/remote")
            assert snap["state"] == "on", snap
            assert (await get_json(base + P + "/api/modules"))[1] == {"where": "remote"}      # the remote's modules
            assert (await get_json(base + P + "/api/projects"))[1] == {"where": "local"}      # projects stay here
            # a call over the tunnel to ComfyUI's own endpoint
            assert (await get_json(base + "/prompt", method="POST", data=b"{}"))[1] == {"prompt_id": "p1"}
            # the page's live socket
            async with aiohttp.ClientSession() as s:
                async with s.ws_connect(base.replace("http", "ws") + "/ws") as w:
                    await w.send_str("hi")
                    assert (await w.receive()).data == "echo:hi"
            # disconnect: back to local
            await get_json(base + P + "/api/remote/disconnect", method="POST")
            assert (await get_json(base + P + "/api/modules"))[1] == {"where": "local"}
            assert (await get_json(base + "/prompt", method="POST", data=b"{}"))[1] == {"where": "local"}
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def test_connection_lost_falls_back_to_local():
    fake = FakeRemote()

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert (await get_json(base + P + "/api/modules"))[1] == {"where": "remote"}
            sshd.stop()
            deadline = time.time() + 10
            while remote.Conn.client.get_transport().is_active() and time.time() < deadline:
                await asyncio.sleep(0.1)
            assert (await get_json(base + P + "/api/modules"))[1] == {"where": "local"}
            assert "lost" in (await get_json(base + P + "/api/remote"))[1]["message"]
        finally:
            await near.close()
            await far.close()

    run(go())


def test_wrong_password_and_no_comfy_say_so():
    async def go():
        sshd = SshServer(lambda cmd: "")
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="nope"))
            assert remote.Conn.state == "failed" and "refused the login" in remote.Conn.message
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert remote.Conn.state == "failed" and "no ComfyUI answers" in remote.Conn.message
        finally:
            sshd.stop()

    run(go())


def test_media_a_prompt_names_is_copied_across_once(tmp_path):
    fake = FakeRemote()
    saved = media.save_upload("a.png", b"\x89PNG\r\n\x1a\n" + b"x" * 40)

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            body = ('{"prompt": {"1": {"inputs": {"image": "%s"}}}}' % saved["id"]).encode()
            await get_json(base + "/prompt", method="POST", data=body)
            assert saved["id"] in fake.media and fake.media[saved["id"]].startswith(b"\x89PNG")
            fake.media.clear()
            await get_json(base + "/prompt", method="POST", data=body)
            assert fake.media == {}                                  # already there, not sent twice
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def test_older_remote_is_updated_restarted_then_connected():
    """No FunUI version there: the remote is brought to this branch, ComfyUI there is restarted, then we connect."""
    fake = FakeRemote(version=None)
    state = {"killed": False}

    def answer(cmd):
        if "system_stats" in cmd and "for p in" in cmd:
            return f"{state['port']}\n"
        if cmd.startswith("ss -ltnp"):
            return "4242\n"
        if "readlink /proc/4242/exe" in cmd:
            return "/venv/bin/python\n/srv/comfy\n"
        if "command -v" in cmd and "setsid" not in cmd:
            return "/venv/bin/python\n"
        if cmd.startswith("cat /proc/4242/cmdline"):
            return b"/venv/bin/python\0main.py\0--listen\0"
        if cmd.startswith("cat /proc/4242/environ"):
            return b"PATH=/usr/bin\0HOME=/root\0"
        if "pyproject.toml" in cmd and cmd.startswith("grep"):
            return ""                                               # FunUI is not there
        if cmd.startswith("git clone"):
            return ""
        if "pip install" in cmd:
            return ""
        if "setsid nohup" in cmd:
            fake.version, fake.commit = "9.9.9", "abc"             # ComfyUI came back with the new FunUI
            return ""
        return ""

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        state["port"] = far.port
        sshd = SshServer(answer)
        orig = remote._git_here
        remote._git_here = lambda *a: "dev" if "--abbrev-ref" in a else "https://example.invalid/FunUI"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert remote.Conn.state == "on", remote.Conn.message
            joined = "\n".join(sshd.commands)
            assert "git clone -q --depth 50 -b dev https://example.invalid/FunUI /srv/comfy/custom_nodes/FunUI" in joined
            assert "/venv/bin/python -m pip install" in joined
            assert "cd /srv/comfy" in joined and "/venv/bin/python main.py --listen" in joined and "setsid nohup sh -c" in joined
            assert joined.count("setsid nohup") == 1 and "kill 4242" in joined          # stop, wait and start are one script on the remote machine: a Cancel here cannot leave it stopped
            start = [c for c in sshd.commands if "setsid nohup" in c][0]
            assert "HOME=/root" not in start and any("HOME=/root" in c and "FUNUI_ENV_END" in c for c in sshd.commands)      # the environment never sits on the command line of the running restart
            assert "Downloading FunUI onto the remote machine" in remote.Conn.steps
            assert "Restarting ComfyUI on the remote machine" in remote.Conn.steps
        finally:
            remote._git_here = orig
            sshd.stop()
            await far.close()

    run(go())


def test_cancel_while_connecting_leaves_nothing_stuck_and_a_late_finish_changes_nothing():
    release = threading.Event()

    def slow(cmd):
        release.wait(10)                                    # the scan takes "forever"
        return "1\n"

    async def go():
        sshd = SshServer(slow)
        try:
            task = asyncio.ensure_future(remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw")))
            deadline = time.time() + 5
            while remote.Conn.state != "working" or "Looking for ComfyUI on the remote machine" not in remote.Conn.steps:
                assert time.time() < deadline
                await asyncio.sleep(0.05)
            remote.drop()                                   # Cancel
            assert remote.Conn.state == "off"
            release.set()
            await asyncio.wait_for(task, 20)
            assert remote.Conn.state == "off" and remote.Conn.client is None      # the late result was ignored
        finally:
            release.set()
            sshd.stop()

    run(go())


def test_a_link_that_stops_answering_is_dropped(monkeypatch):
    fake = FakeRemote()
    monkeypatch.setattr(remote, "WATCH_EVERY", 0.2)
    monkeypatch.setattr(remote, "WATCH_MISSES", 2)

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert remote.Conn.state == "on"
            monkeypatch.setattr(ssh, "ping", lambda *a, **k: False)       # silent: the socket is open, nobody answers
            deadline = time.time() + 5
            while remote.Conn.state == "on" and time.time() < deadline:
                await asyncio.sleep(0.1)
            snap = (await get_json(base + P + "/api/remote"))[1]
            assert snap["state"] == "off" and "stopped answering" in snap["message"]
            assert (await get_json(base + P + "/api/modules"))[1] == {"where": "local"}
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def test_remote_comfyui_down_or_hung_gives_a_sentence_not_a_hang():
    """The tunnel is fine but nothing listens behind it: the call answers 502 with why."""
    fake = FakeRemote()

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            dead = socket.socket()
            dead.bind(("127.0.0.1", 0))
            dead_port = dead.getsockname()[1]
            dead.close()                                    # a port nothing listens on
            remote.Conn.forward = ssh.Forward(remote.Conn.client.get_transport(), "127.0.0.1", dead_port)   # ComfyUI there went away; SSH stays up
            status, body = await get_json(base + P + "/api/modules")
            assert status == 502 and body["why"].startswith("The remote machine did not answer")
            assert remote.Conn.state == "on"                # SSH itself is fine: the page can retry or disconnect
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def test_a_changed_host_key_is_refused_until_the_person_trusts_the_new_one(tmp_path):
    async def go():
        first = SshServer(lambda cmd: "")
        try:
            await remote.connect(ssh.Login("127.0.0.1", first.port, "root", password="pw"))
            assert remote.Conn.state == "failed" and "no ComfyUI answers" in remote.Conn.message     # the key was kept at first contact
            assert remote.HOSTS_FILE.exists()
            first.key = paramiko.RSAKey.generate(2048)                                             # another machine behind the same address
            await remote.connect(ssh.Login("127.0.0.1", first.port, "root", password="pw"))
            assert remote.Conn.state == "failed" and "not the one FunUI saw the first time" in remote.Conn.message
            assert remote.snapshot()["hostkey"] is True
            assert "SHA256:" in remote.Conn.message                                                 # the person can compare it with the machine's own
            assert all("pw" not in c for c in first.commands)
            await remote.connect(ssh.Login("127.0.0.1", first.port, "root", password="pw", trust_new=True))
            assert "no ComfyUI answers" in remote.Conn.message and remote.snapshot()["hostkey"] is False     # trusted: the login went through
            await remote.connect(ssh.Login("127.0.0.1", first.port, "root", password="pw"))
            assert "no ComfyUI answers" in remote.Conn.message                                      # and the new key is the kept one
        finally:
            first.stop()

    run(go())


def test_render_routes_of_a_project_say_they_are_not_available_while_connected():
    fake = FakeRemote()

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            status, body = await get_json(base + P + "/api/m/render/projects/abc/render", method="POST", data=b"{}")
            assert status == 409 and "not available in Remote Mode" in body["why"] and "Disconnect" in body["why"]
            status, body = await get_json(base + P + "/api/m/render/gone", method="POST", data=b'{"files":[]}')
            assert status == 200 and body == {"known": False, "gone": []}, "no machine's answer says a render is gone while connected"
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def test_media_inside_a_json_text_is_copied(tmp_path):
    fake = FakeRemote()
    saved = media.save_upload("a.png", b"\x89PNG\r\n\x1a\n" + b"x" * 40)

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            import json as _json
            guide = _json.dumps({"prompt": {"1": {"inputs": {"frames": _json.dumps([{"media_id": saved["id"], "at": 1}])}}}})      # the id sits inside an escaped string
            await get_json(base + "/prompt", method="POST", data=guide.encode())
            assert saved["id"] in fake.media
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def test_the_tunnel_forgets_connections_that_ended(monkeypatch):
    async def go():
        far = TestServer(FakeRemote().app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            base = f"http://127.0.0.1:{remote.Conn.forward.local_port}"
            for _ in range(30):
                async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True)) as s:
                    async with s.get(base + "/system_stats") as r:
                        await r.read()
            await asyncio.sleep(0.3)
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True)) as s:
                async with s.get(base + "/system_stats") as r:
                    await r.read()
            assert len(remote.Conn.forward._open) < 20, len(remote.Conn.forward._open)
        finally:
            sshd.stop()
            await far.close()

    run(go())


def test_a_server_that_runs_commands_but_no_longer_carries_connections_is_noticed():
    async def go():
        far = TestServer(FakeRemote().app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert await asyncio.to_thread(ssh.ping, remote.Conn.client, 3, remote.Conn.forward.local_port) is True
            far_port = remote.Conn.forward.local_port
            await far.close()                                       # ComfyUI there goes away, the machine and its SSH stay
            assert await asyncio.to_thread(ssh.ping, remote.Conn.client, 3, far_port) is False
        finally:
            sshd.stop()

    run(go())


def test_a_key_that_needs_its_passphrase_gets_a_sentence():
    assert "passphrase" in ssh.reason(paramiko.SSHException("encountered RSA key, expected OPENSSH key"))


def test_a_media_copy_the_remote_refuses_is_said_and_the_call_is_not_sent_without_it():
    fake = FakeRemote()
    fake.mirror_code = 500
    saved = media.save_upload("a.png", b"\x89PNG\r\n\x1a\n" + b"x" * 40)

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        sshd = SshServer(lambda cmd: f"{far.port}\n" if "system_stats" in cmd else "")
        near = TestServer(local_app())
        await near.start_server()
        base = f"http://127.0.0.1:{near.port}"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            body = ('{"prompt": {"1": {"inputs": {"image": "%s"}}}}' % saved["id"]).encode()
            status, answer = await get_json(base + "/prompt", method="POST", data=body)
            assert status == 502 and "did not take a media file" in answer["why"] and "500" in answer["why"], answer
            assert fake.got == []
        finally:
            sshd.stop()
            await near.close()
            await far.close()

    run(go())


def _stale_remote(fake, state, head):
    def answer(cmd):
        if "system_stats" in cmd and "for p in" in cmd:
            return f"{state['port']}\n"
        if cmd.startswith("ss -ltnp"):
            return "4242\n"
        if "readlink /proc/4242/exe" in cmd:
            return "/venv/bin/python\n/srv/comfy\n"
        if "command -v" in cmd and "setsid" not in cmd:
            return "/venv/bin/python\n"
        if cmd.startswith("cat /proc/4242/cmdline"):
            return b"/venv/bin/python\0main.py\0"
        if cmd.startswith("cat /proc/4242/environ"):
            return b"PATH=/usr/bin\0"
        if cmd.startswith("grep"):
            return "/srv/comfy/custom_nodes/FunUI/pyproject.toml\n"
        if "rev-parse HEAD" in cmd:
            return head + "\n"
        if "setsid nohup" in cmd:
            threading.Timer(1.0, lambda: setattr(fake, "version", "9.9.9")).start()        # the old ComfyUI answers a moment longer
            return ""
        return ""
    return answer


def test_files_already_updated_but_still_running_old_are_restarted_and_the_overlap_is_waited_out():
    fake = FakeRemote(version="8.0.0")
    state = {}

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        state["port"] = far.port
        sshd = SshServer(_stale_remote(fake, state, "aaaa"))
        orig = remote._git_here
        remote._git_here = lambda *a: "dev" if "--abbrev-ref" in a else "https://example.invalid/FunUI"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert remote.Conn.state == "on", remote.Conn.message
            assert "setsid nohup" in "\n".join(sshd.commands) and "pip install" in "\n".join(sshd.commands)          # the requirements are checked again: an install that failed on the last try is not forgotten
        finally:
            remote._git_here = orig
            sshd.stop()
            await far.close()

    run(go())


def test_a_relative_main_py_in_the_arguments_is_placed_by_the_folder_the_process_runs_in(monkeypatch):
    out = {"ss": "4242\n", "readlink": "/venv/bin/python\n/srv/comfy\n"}

    def fake_run(client, cmd, timeout=60, raw=False):
        if cmd.startswith("ss -ltnp"):
            return 0, out["ss"], ""
        if cmd.startswith("readlink"):
            return 0, out["readlink"], ""
        if "cmdline" in cmd:
            return 0, b"/venv/bin/python\0main.py\0", ""
        return 0, b"" if raw else "", ""
    monkeypatch.setattr(ssh, "run", fake_run)
    found = ssh.describe_comfy(None, 8188, {"system": {"argv": ["main.py"]}})
    assert found.folder == "/srv/comfy"


def test_the_password_is_never_offered_as_the_login_when_a_key_is_given(monkeypatch, tmp_path):
    seen = {}

    class Client:
        def set_missing_host_key_policy(self, _): pass
        def load_host_keys(self, _): pass
        def get_host_keys(self): return {}
        def connect(self, *a, **kw): seen.update(kw); raise paramiko.AuthenticationException("no")
        def close(self): pass
    monkeypatch.setattr(ssh.paramiko, "SSHClient", Client)
    with pytest.raises(ssh.RemoteError):
        ssh.connect(ssh.Login("h", 22, "root", key="k", password="phrase"))
    assert seen["password"] is None and seen["passphrase"] == "phrase"


def test_a_pin_file_nobody_can_read_does_not_block_connecting():
    async def go():
        remote.HOSTS_FILE.write_text("this line is not a host key entry\n")
        sshd = SshServer(lambda cmd: "")
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert "no ComfyUI answers" in remote.Conn.message
        finally:
            sshd.stop()

    run(go())


def test_the_tunnel_is_never_reached_through_a_proxy_from_the_environment(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")

    async def go():
        far = TestServer(FakeRemote().app())
        await far.start_server()
        try:
            return await asyncio.to_thread(ssh.http_get_json, far.port, P + "/api/health")
        finally:
            await far.close()
    assert run(go())["version"] == "9.9.9"


def test_an_empty_argument_stays_and_a_venv_python_is_the_one_it_was_started_by(monkeypatch):
    def fake_run(client, cmd, timeout=60, raw=False):
        if cmd.startswith("ss -ltnp"):
            return 0, "4242\n", ""
        if cmd.startswith("readlink"):
            return 0, "/usr/bin/python3.12\n/srv/comfy\n", ""
        if "cmdline" in cmd:
            return 0, b"/venv/bin/python\0main.py\0--extra-model-paths-config\0\0--port\0\0".replace(b"\0\0--port\0\0", b"\0\0--port\0"), ""
        return 0, b"" if raw else "", ""
    monkeypatch.setattr(ssh, "run", fake_run)
    found = ssh.describe_comfy(None, 8188, {"system": {"argv": ["main.py"]}})
    assert found.exe == "/venv/bin/python" and "" in found.argv and found.argv[-1] == "--port"


class _Pipe:
    def __init__(self, data, code=0):
        self._data, self.channel = data, self
        self._code = code

    def read(self):
        return self._data

    def recv_exit_status(self):
        return self._code


class _Client:
    """A remote machine that answers `command -v` with `found` and records every other command."""
    def __init__(self, found):
        self.found, self.seen = found, []

    def exec_command(self, cmd, timeout=None):
        self.seen.append(cmd)
        out = (self.found + "\n").encode() if "command -v" in cmd else b""
        return None, _Pipe(out), _Pipe(b"")


def test_a_restart_whose_program_is_gone_stops_before_anything_is_stopped():
    comfy = ssh.Comfy(port=8188, pid=4242, argv=("/gone/venv/bin/python", "main.py"), cwd="/srv/comfy", env=("PATH=/usr/bin",))
    client = _Client("")
    with pytest.raises(ssh.RemoteError, match="not there any more"):
        ssh.restart_comfy(client, comfy, lambda _m: None, wait=1)
    assert not any("kill" in c or "setsid" in c or "funui_restart" in c for c in client.seen), "ComfyUI was left running as it was"


def test_a_bare_python_is_resolved_the_way_the_running_process_saw_it():
    cmd = ssh._find_program(("PATH=/venv/bin:/usr/bin", "HOME=/root"), "python")
    assert cmd.startswith("env -i PATH=/venv/bin:/usr/bin HOME=/root sh -c") and "command -v" in cmd and cmd.rstrip().endswith("python 2>/dev/null")


def test_a_restart_that_was_told_to_stop_but_had_not_stopped_says_it_goes_on_there():
    class Alive(_Client):
        def exec_command(self, cmd, timeout=None):
            self.seen.append(cmd)
            out = b"alive\n" if cmd.startswith("kill -0 4242") else (b"/venv/bin/python\n" if "command -v" in cmd else b"")
            return None, _Pipe(out), _Pipe(b"")
    comfy = ssh.Comfy(port=8188, pid=4242, argv=("/venv/bin/python", "main.py"), cwd="/srv/comfy", env=("PATH=/usr/bin",))
    client = Alive("")
    with pytest.raises(ssh.RemoteError, match="had not stopped when the time ran out"):
        ssh.restart_comfy(client, comfy, lambda _m: None, wait=1.2)
    assert not any(c.startswith("rm -f") for c in client.seen), "the restart script still needs its file"


def test_what_belongs_to_this_computers_files_stays_here_while_connected():
    base = remote.P
    assert remote.is_local(base + "/api/m/refsheet/make") and not remote.is_local(base + "/api/m/render/gone")
    assert not remote.is_local(base + "/api/m/render/projects/x")


def test_a_restart_that_cannot_be_launched_says_so_and_removes_the_environment_file():
    class NoSetsid(_Client):
        def exec_command(self, cmd, timeout=None):
            self.seen.append(cmd)
            if "command -v setsid" in cmd:
                return None, _Pipe(b"", 1), _Pipe(b"")
            return super().exec_command(cmd, timeout)
    comfy = ssh.Comfy(port=8188, pid=4242, argv=("/venv/bin/python", "main.py"), cwd="/srv/comfy", env=("PATH=/usr/bin",))
    client = NoSetsid("/venv/bin/python")
    with pytest.raises(ssh.RemoteError, match="still running as it was"):
        ssh.restart_comfy(client, comfy, lambda _m: None, wait=1)
    assert any(c.startswith("rm -f /srv/comfy/funui_restart.sh") for c in client.seen)


def test_a_login_file_that_is_not_an_object_is_read_as_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "CONFIG_FILE", tmp_path / "remote.json")
    (tmp_path / "remote.json").write_text("[]")
    assert remote.saved_login()["host"] == ""


def test_a_remote_that_is_generating_is_not_restarted_to_place_funui_there():
    fake = FakeRemote(version=None)
    fake.busy = True
    state = {}

    def answer(cmd):
        if "system_stats" in cmd and "for p in" in cmd:
            return f"{state['port']}\n"
        if cmd.startswith("ss -ltnp"):
            return "4242\n"
        if "readlink /proc/4242/exe" in cmd:
            return "/venv/bin/python\n/srv/comfy\n"
        if "command -v" in cmd:
            return "/venv/bin/python\n"
        if cmd.startswith("cat /proc/4242/cmdline"):
            return b"/venv/bin/python\0main.py\0--listen\0"
        return ""

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        state["port"] = far.port
        sshd = SshServer(answer)
        orig = remote._git_here
        remote._git_here = lambda *a: "dev" if "--abbrev-ref" in a else "https://example.invalid/FunUI"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert remote.Conn.state != "on" and "generating" in remote.Conn.message
            joined = "\n".join(sshd.commands)
            assert not any(w in joined for w in ("setsid", "kill ", "git clone", "git -C", "pip install"))          # nothing there was touched
        finally:
            remote._git_here = orig
            sshd.stop()
            await far.close()

    run(go())


def test_a_copy_goes_under_the_name_the_person_gave_with_the_stored_extension(tmp_path):
    from pathlib import Path
    assert remote._copy_name({"name": "Hero shot.png", "filename": "a8f1.png"}, Path("a8f1.png")) == "Hero shot.png"
    assert remote._copy_name({"name": "Hero shot", "filename": "a8f1.mp4"}, Path("a8f1.mp4")) == "Hero shot.mp4"
    assert remote._copy_name({"name": "x.JPG", "filename": "a8f1.jpg"}, Path("a8f1.jpg")) == "x.JPG"
    assert remote._copy_name({"filename": "a8f1.png"}, Path("a8f1.png")) == "a8f1.png"
    assert remote._copy_name({"name": "Scene 2.5x", "filename": "a8f1.png"}, Path("a8f1.png")) == "Scene 2.5x.png"      # a dot inside the name is part of it


def test_a_remote_that_will_not_say_whether_it_is_generating_is_not_restarted():
    fake = FakeRemote(version=None)
    fake.queue_status = 500
    state = {}

    def answer(cmd):
        if "system_stats" in cmd and "for p in" in cmd:
            return f"{state['port']}\n"
        if cmd.startswith("ss -ltnp"):
            return "4242\n"
        if "readlink /proc/4242/exe" in cmd:
            return "/venv/bin/python\n/srv/comfy\n"
        if "command -v" in cmd:
            return "/venv/bin/python\n"
        if cmd.startswith("cat /proc/4242/cmdline"):
            return b"/venv/bin/python\0main.py\0--listen\0"
        return ""

    async def go():
        far = TestServer(fake.app())
        await far.start_server()
        state["port"] = far.port
        sshd = SshServer(answer)
        orig = remote._git_here
        remote._git_here = lambda *a: "dev" if "--abbrev-ref" in a else "https://example.invalid/FunUI"
        try:
            await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
            assert remote.Conn.state != "on" and "not telling" in remote.Conn.message
            assert "setsid" not in "\n".join(sshd.commands)
        finally:
            remote._git_here = orig
            sshd.stop()
            await far.close()

    run(go())


def test_prompts_waiting_or_an_answer_without_a_queue_also_keep_a_remote_from_being_touched():
    for attr, value in (("waiting", True), ("queue_body", {})):
        fake = FakeRemote(version=None)
        setattr(fake, attr, value)
        state = {}

        def answer(cmd, state=state):
            if "system_stats" in cmd and "for p in" in cmd:
                return f"{state['port']}\n"
            if cmd.startswith("ss -ltnp"):
                return "4242\n"
            if "readlink /proc/4242/exe" in cmd:
                return "/venv/bin/python\n/srv/comfy\n"
            if "command -v" in cmd:
                return "/venv/bin/python\n"
            if cmd.startswith("cat /proc/4242/cmdline"):
                return b"/venv/bin/python\0main.py\0--listen\0"
            return ""

        async def go(fake=fake, state=state, answer=answer):
            far = TestServer(fake.app())
            await far.start_server()
            state["port"] = far.port
            sshd = SshServer(answer)
            try:
                await remote.connect(ssh.Login("127.0.0.1", sshd.port, "root", password="pw"))
                assert remote.Conn.state != "on"
                assert not any(w in "\n".join(sshd.commands) for w in ("setsid", "kill ", "git clone", "pip install"))
            finally:
                sshd.stop()
                await far.close()

        run(go())
