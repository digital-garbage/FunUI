"""Update, Switch branch and Roll back, done on this computer and followed by the connected backend.

The app's Settings ▸ Updates buttons call these (the paths v5 served). The code here moves first; then the
backend follows: one running from this same folder restarts on the new code, one elsewhere (over SSH, or a
link) moves its own copy to the same branch and commit and restarts. Then this app restarts and the page
reloads. It always restarts, as ComfyUI's update does: a run still going is stopped and the answer says so.
"""

import asyncio
import logging

from aiohttp import web

from core import update as u

from .connection import ServerError

log = logging.getLogger(__name__)
UPDATE_SECONDS = 900      # a backend that moves its own code runs git and pip before it answers: that takes longer than an ordinary call


def _needs(got: dict) -> str:
    """What went wrong with the backend's own requirements in an update, as a sentence with a space in front, or ""."""
    q = got.get("requirements")
    if not isinstance(q, dict) or q.get("ok") is not False:
        return ""
    first = next((line.strip() for line in str(q.get("detail") or "").splitlines() if line.strip()), "no reason was given")
    return f" Installing its requirements FAILED: {first}"


def _aside(got: dict) -> str:
    """Where a backend put its own changed files to make room for the new code, as a sentence with a space in front, or ""."""
    return (f" Files changed on the backend's computer were set aside first (\"{got['stashed']}\"): git stash pop in its FunUI folder brings them back."
            if got.get("stashed") else "")


def _free(conn, done: dict) -> None:
    """No restart of the backend takes them along, so what "Update and clean" deletes goes by itself."""
    if done:
        try:
            conn._json("POST", "/api/storage/clean", done)
        except ServerError:
            pass                                              # it is at work, or gone: they go with the next restart, update or stop


def follow(backend, local_branch: str, local_commit: str, moved: bool, force: bool = True, clean: bool = False) -> dict:
    """The backend's part, as {"connected", "how", "say", ...}. Never raises: the code here already moved. `clean`: the results this computer
    has already and the temporary files go from the backend; without it nothing there is deleted."""
    session = backend.session
    if session is None or session.conn is None:
        return {"connected": False, "say": "No backend is connected; it takes the new code when it next starts."}
    conn = session.conn
    try:
        code = (conn.health() or {}).get("code") or {}
    except ServerError as exc:
        return {"connected": True, "error": str(exc), "say": f"The backend did not answer, so it was not updated: {exc}"}
    done = {"done_with": backend.done_with(), "mode": "clean"} if clean else {}
    same_folder = session.mode == "local" and code.get("repo") == str(u.REPO_ROOT)
    stale = bool(code.get("running")) and not u.same_commit(code.get("running"), code.get("commit"))      # the folder moved, the server did not restart
    if same_folder:
        if not moved and not stale and not force:
            return {"connected": True, "how": "same folder", "say": "The backend runs from this folder: nothing to change."}
        if getattr(session, "child", None) is not None:
            _free(conn, done)
            return {"connected": True, "how": "same folder", "restarting": True,
                    "say": "The backend this app started restarts with it, on the new code."}
        try:
            conn._json("POST", "/api/restart", {"mode": "keep", "drop_queue": True, **done}, ok=(200, 202))
            return {"connected": True, "how": "same folder", "restarting": True,
                    "say": "The backend restarts on the new code too."}
        except ServerError as exc:
            return {"connected": True, "how": "same folder", "error": str(exc),
                    "say": f"The backend could not restart: {exc} Restart it from Settings ▸ Updates."}
    if not code:
        return {"connected": True, "how": "elsewhere", "error": "no git",
                "say": "The backend does not say which code it runs (not a git checkout), so update it by hand."}
    if code.get("branch") == local_branch and u.same_commit(code.get("commit"), local_commit):
        if not stale and not force:
            return {"connected": True, "how": "elsewhere", "say": "The backend already runs the same code."}
        try:
            conn._json("POST", "/api/restart", {"mode": "keep", "drop_queue": True, **done}, ok=(200, 202))
            return {"connected": True, "how": "elsewhere", "restarting": True,
                    "say": "The backend had the new code on disk but was still running the old one: it restarts now."}
        except ServerError as exc:
            return {"connected": True, "how": "elsewhere", "error": str(exc),
                    "say": f"The backend runs old code and could not restart: {exc}"}
    try:
        got = conn._json("POST", "/api/update", {"branch": local_branch, "commit": local_commit, "drop_queue": True, **done}, ok=(200, 202), timeout=UPDATE_SECONDS)
    except ServerError as exc:
        _free(conn, done)
        return {"connected": True, "how": "elsewhere", "error": str(exc),
                "say": f"The backend was not updated: {exc}"}
    if got.get("restarting"):
        return {"connected": True, "how": "elsewhere", "restarting": True, **got, "needs": _needs(got).strip(),
                "say": f"The backend moved to {local_branch} {local_commit[:8]} and restarts.{_aside(got)}{_needs(got)}"}
    _free(conn, done)
    return {"connected": True, "how": "elsewhere", **got, "say": "The backend already had this code."}


def lag(backend, local_branch: str, local_commit: str) -> dict:
    """Whether the connected backend runs other code than this app, so Update has something to do even when this app's
    own copy is up to date: {"behind": bool, "say": a sentence}. Never raises."""
    session = backend.session
    if session is None or session.conn is None:
        return {"behind": False, "say": ""}
    try:
        code = (session.conn.health() or {}).get("code") or {}
    except ServerError:
        return {"behind": False, "say": ""}
    if not code:
        return {"behind": False, "say": ""}
    stale = bool(code.get("running")) and not u.same_commit(code.get("running"), code.get("commit"))
    if session.mode == "local" and code.get("repo") == str(u.REPO_ROOT):
        return {"behind": stale, "say": "The backend still runs the code from before the last update." if stale else ""}
    if code.get("branch") != local_branch:
        return {"behind": True, "say": f"The backend is on {code.get('branch') or 'another branch'}, this app on {local_branch}."}
    if not u.same_commit(code.get("commit"), local_commit) or stale:
        return {"behind": True, "say": "The backend runs older code than this app."}
    return {"behind": False, "say": ""}


def switch(conn, local_branch: str, local_commit: str, wait: float = 240.0, poll=1.5) -> dict:
    """Move a connected backend that runs other code than this app (another branch, or the same one at another commit) to this app's branch and
    commit, then wait for it to restart. Jobs running there are never dropped: the backend refuses while one runs. Nothing
    kept there is deleted.
    -> {"say": a sentence for the person ("" when nothing needed doing), "restarting": whether the backend restarted on the new code,
    "blocked": whether it refused because of a job or because it has local changes}. Never raises: the connection stays whatever happens here."""
    import time
    try:
        code = (conn.health() or {}).get("code") or {}
    except ServerError as exc:
        return {"say": f"The backend did not report its running version: {exc}", "restarting": False, "blocked": True}
    if not code or not local_branch:
        return {"say": "The backend or app did not report its version.", "restarting": False, "blocked": True}
    same_checkout = code.get("branch") == local_branch and u.same_commit(code.get("commit"), local_commit)
    stale = bool(code.get("running")) and not u.same_commit(code.get("running"), local_commit)
    if same_checkout and not stale:
        return {"say": "", "restarting": False, "blocked": False}
    if code.get("dirty"):
        return {"say": f"The backend runs {code.get('branch')} with local changes, so it was left on its own code (this app is on {local_branch}).",
                "restarting": False, "blocked": True}
    try:
        if same_checkout:
            got = conn._json("POST", "/api/restart", {"mode": "keep", "drop_queue": False}, ok=(200, 202))
        else:
            got = conn._json("POST", "/api/update", {"branch": local_branch, "commit": local_commit, "drop_queue": False}, ok=(200, 202), timeout=UPDATE_SECONDS)
    except ServerError as exc:
        if same_checkout:
            return {"say": f"The backend could not restart on the current code: {exc}", "restarting": False, "blocked": True}
        if "code moved" in str(exc):                              # moved, but a job arrived before the restart: say what is true
            return {"say": str(exc), "restarting": False, "blocked": True}
        return {"say": f"The backend runs {code.get('branch') or 'other code'} but this app is on {local_branch}; it was not moved: {exc}",
                "restarting": False, "blocked": True}
    stash_note = _aside(got) + _needs(got)
    if not got.get("restarting"):
        return {"say": f"The backend is on {local_branch} now.{stash_note}", "restarting": False, "blocked": False}
    deadline = time.monotonic() + wait
    time.sleep(poll)
    while time.monotonic() < deadline:
        try:
            now = (conn.health() or {}).get("code") or {}
            if now.get("branch") == local_branch and u.same_commit(now.get("commit"), local_commit) and u.same_commit(now.get("running"), local_commit):
                say = (f"The backend restarted on {local_branch} {local_commit[:8]}." if same_checkout else
                       f"The backend moved from {code.get('branch') or 'its code'} to {local_branch} and restarted.") + stash_note
                return {"say": say, "restarting": True, "blocked": False, "confirmed": True, "needs": _needs(got).strip()}
        except ServerError:
            pass                                                 # restarting: not answering yet
        time.sleep(poll)
    return {"say": f"The backend has not confirmed that it restarted on {local_branch}. Give it a minute, or restart it from Settings.{_needs(got)}",
            "restarting": True, "blocked": False, "confirmed": False, "needs": _needs(got).strip()}


def register(table, base: str, backend, runs) -> None:
    lock = asyncio.Lock()

    async def off(fn, *args, **kw):
        return await asyncio.get_running_loop().run_in_executor(None, lambda: fn(*args, **kw))

    def restart_soon():
        def fire():
            from core import restart as restart_mod
            try:
                backend.close()              # our own backend stops (the new app starts it again), a tunnel closes
            except Exception:  # noqa: BLE001
                pass
            try:
                restart_mod.restart()
            except Exception as exc:  # noqa: BLE001 -- say it: the page was told "restarting"
                import logging
                logging.getLogger(__name__).error("FunUI could not restart itself: %s. Start it again by hand.", exc)
        asyncio.get_running_loop().call_later(0.7, fire)

    async def act(action, clean=False, **kw):
        if lock.locked():
            return web.json_response({"detail": "An update is already running."}, status=409)
        async with lock:
            why = await off(backend.held)
            if why:
                return web.json_response({"detail": why}, status=409)
            live = runs.queue()
            from core import jobs
            lost = len(live["running"]) + len(live["pending"]) + jobs.busy()      # an update restarts anyway: these are stopped with it
            try:
                head = await off(u._current_commit)
                result = await off(u.serialised, action, **kw) or {}
                branch, commit = await off(u._current_branch), await off(u._current_commit)
            except u.GitUpdateError as exc:
                return web.json_response({"detail": str(exc)}, status=400)
            moved = commit != head                      # a switch pulls after the checkout, so its own "before" is not HEAD's
            if moved:
                result.update(before=head, after=commit, updated=True)
            result["backend"] = await off(follow, backend, branch, commit, moved, clean=clean)
            if lost:
                result["stopped_runs"] = lost
            restart_soon()                                  # always, moved or not
            return web.json_response({"restarting": True, **result})

    @table.get(base + "/api/git/backend")
    async def _backend(_req):
        """Whether the connected backend lags this app's code (Settings ▸ Updates says so beside its own status)."""
        try:
            branch, commit = await off(u._current_branch), await off(u._current_commit)
        except u.GitUpdateError:                         # no git here: nothing to compare the backend with
            return web.json_response({"behind": False, "say": ""})
        return web.json_response(await off(lag, backend, branch, commit))

    @table.post(base + "/api/git/backend/switch")
    async def _switch(_req):
        """The person said yes to moving the connected backend to this app's branch and commit: it restarts there once. Never automatic."""
        try:
            branch, commit = await off(u._current_branch), await off(u._current_commit)
        except u.GitUpdateError as exc:
            return web.json_response({"restarting": False, "blocked": True, "say": str(exc)})
        session = backend.session
        if session is None or session.conn is None:
            return web.json_response({"restarting": False, "blocked": True, "say": "No backend is connected."})
        got = await off(switch, session.conn, branch, commit)
        return web.json_response(got)

    @table.post(base + "/api/git/update")
    async def _update(req):
        """`mode`: "clean" also deletes the results this computer has, and the temporary files, on the backend; anything else keeps all."""
        body = await req.json() if req.can_read_body else {}
        branch = str((body or {}).get("branch") or "").strip() or None
        return await act(u.pull, clean=(body or {}).get("mode") == "clean", branch=branch, install_deps=True)

    @table.post(base + "/api/git/checkout")
    async def _checkout(req):
        body = await req.json() if req.can_read_body else {}
        branch = str((body or {}).get("branch") or "").strip()
        if not branch:
            return web.json_response({"detail": "Which branch? Name one."}, status=400)
        return await act(u.checkout, branch=branch, pull_after=True, install_deps=True)

    @table.post(base + "/api/git/rollback")
    async def _rollback(_req):
        return await act(u.rollback)
