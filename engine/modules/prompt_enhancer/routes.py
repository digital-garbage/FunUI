"""The enhancer's screen calls: the Enhance panel (engine, models, downloads), the Chat tab, the Helper and the rewrites' history."""

import asyncio
import time

from aiohttp import web

from .nodes import RUNS


class _Table:
    """Collects the handlers a v5-style `routes(table, base, web)` registers: (METHOD, "/sub", handler)."""

    def __init__(self):
        self.rows = []

    def _add(self, method):
        def deco(path):
            def wrap(fn):
                self.rows.append((method, path, fn))
                return fn
            return wrap
        return deco

    def __getattr__(self, name):
        if name in ("get", "post", "delete", "put"):
            return self._add(name.upper())
        raise AttributeError(name)


def _kind(family, has_picture) -> str:
    import importlib

    from shared.contract import read_model, validate_model

    from . import enhance
    if not family or not family.isidentifier():
        return "video"
    try:
        name = f"engine.models.{family}"
        model = validate_model(read_model(importlib.import_module(name)), source=name)
    except Exception:                                  # noqa: BLE001 -- a model this computer does not have: the video texts
        return "video"
    return enhance.kind_of(model.outputs, model.traits, has_picture)


def _routes(table, base, web):
    @table.get(base + "/defaults")
    async def _defaults(req):
        """What an empty field means, so the Composer can show it. `?family=` (and `&picture=1` when the scene gives the model a
        picture): the built-in instructions of that model's runs."""
        from . import enhance
        styles = enhance.styles(_kind(req.rel_url.query.get("family"), req.rel_url.query.get("picture") == "1"))
        return web.json_response({"instructions": styles["default"],
                                  "reference_intro": enhance.REFERENCE_INTRO,
                                  "styles": styles, "prompts": enhance.defaults(), "macros": enhance.MACROS})

    @table.get(base + "/runs")
    async def _runs(req):
        """The last runs' rewrites, newest last. `?prompt_id=` narrows to one run."""
        want = req.rel_url.query.get("prompt_id")
        runs = [r for r in RUNS if not want or r["prompt_id"] == want]
        return web.json_response({"runs": runs, "now": int(time.time() * 1000)})        # `now`: the app sets its own comments by this clock

    def speed_of(body):
        """The speed settings a request carries: precision, prefix cache, prompt-lookup count."""
        try:
            look = max(0, min(64, int(body.get("lookup_tokens", 0))))
        except (TypeError, ValueError):
            look = 0
        return dict(precision=str(body.get("precision") or "auto"), prefix_cache=body.get("prefix_cache") is not False, lookup_tokens=look, compile_decode=body.get("compile_decode") is True)

    def whole(value):
        """A count from the page; anything that is not one means "not set"."""
        try:
            return int(value or 0)
        except (TypeError, ValueError, OverflowError):
            return 0

    def chat_args(body):
        """The request body of a chat message -> chat_reply's arguments."""
        from . import enhance
        keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")
        sampling = {k: body[k] for k in keys if isinstance(body.get(k), (int, float)) and not isinstance(body.get(k), bool)}
        sampling["do_sample"] = body.get("greedy") is not True
        if isinstance(body.get("seed"), int) and not isinstance(body.get("seed"), bool):
            sampling["seed"] = body["seed"]
        rules = {k: str(v) for k, v in (body.get("rules") or {}).items() if isinstance(v, str)} if isinstance(body.get("rules"), dict) else {}
        budget = body.get("thinking_budget")
        about = body.get("helper") if isinstance(body.get("helper"), dict) else {}
        rows = lambda key, most=3000: [x for x in about.get(key)[:most] if isinstance(x, dict)] if isinstance(about.get(key), list) else []        # noqa: E731
        held = lambda key: about.get(key) if isinstance(about.get(key), dict) else {}        # noqa: E731
        return dict(thinking_budget=budget if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0 else 0, rules=rules, self_edit=body.get("self_edit") is True, notes=str(body.get("notes") or ""), video_length=str(body.get("video_length") or "")[:200], aspect_ratio=str(body.get("aspect_ratio") or "")[:200], encoder_file=str(body.get("encoder_file") or ""), engine_model=str(body.get("engine_model") or "").strip(), speed=speed_of(body), prompts={k: body.get(k) for k in enhance.PROMPT_FIELDS},
                    comments=[str(x) for x in (body.get("comments") or []) if isinstance(x, str)], compact=body.get("compact") is not False,
                    helper=({"negative": (body.get("helper") or {}).get("negative") is not False, "sheet": str((body.get("helper") or {}).get("sheet") or ""), "scenes": whole((body.get("helper") or {}).get("scenes")), "actions": [x for x in ((body.get("helper") or {}).get("actions") or [])[:100] if isinstance(x, dict)], "chat": str((body.get("helper") or {}).get("chat") or "")[:200], "media": rows("media", 20000), "timeline": rows("timeline"), "size": held("size"), "library": held("library"), "playhead": about.get("playhead"), "takes": [str(x) for x in about["takes"]][:20] if isinstance(about.get("takes"), list) else None, "rules": {str(k): str(v) for k, v in list((((body.get("helper") or {}).get("rules")) or {}).items())[:40] if isinstance(v, str)} if isinstance((body.get("helper") or {}).get("rules"), dict) else {}, "inputs": [x for x in ((body.get("helper") or {}).get("inputs") or [])[:4000] if isinstance(x, dict)], "variables": [str(x)[:40] for x in ((body.get("helper") or {}).get("variables") or [])[:300]], "shortcuts": [x for x in ((body.get("helper") or {}).get("shortcuts") or [])[:3000] if isinstance(x, dict)], "settings": [x for x in ((body.get("helper") or {}).get("settings") or [])[:3000] if isinstance(x, dict)]} if isinstance(body.get("helper"), dict) else None), context_tokens=whole(body.get("context_tokens")), max_length=whole(body.get("max_length")), thinking=(body.get("thinking_helper") if isinstance(body.get("helper"), dict) else body.get("thinking_chat")) is not False, **sampling)

    async def chat_body(req):
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not str(body.get("message") or "").strip() or not str(body.get("conversation") or "").strip():
            return None
        return body

    @table.post(base + "/chat")
    async def _chat(req):
        """A live answer in a conversation (the Chat tab): the encoder picked in Enhance answers under its own chat prompt."""
        import asyncio
        from . import nodes
        body = await chat_body(req)
        if body is None:
            return web.json_response({"ok": False, "reply": "", "status": "a conversation and a message are needed"}, status=400)
        args = chat_args(body)
        result = await asyncio.get_running_loop().run_in_executor(None, lambda: nodes.chat_reply(body["conversation"], body["message"], **args))
        return web.json_response(result, status=200 if result["ok"] else 422)

    @table.post(base + "/chat_stream")
    async def _chat_stream(req):
        """The same answer, sent as it forms: server-sent events {"kind": status | thinking | answer | call | result}. Needs an engine model."""
        import asyncio
        import json
        import threading
        from . import engine as eng, nodes
        body = await chat_body(req)
        if body is None or not str(body.get("engine_model") or "").strip():
            return web.json_response({"ok": False, "reply": "", "status": "a conversation, a message and an engine model are needed"}, status=400)
        args = chat_args(body)
        from . import jobs
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()
        for attempt in range(40):                                                  # the request outlives the page that asked it
            try:
                job = jobs.start(body["conversation"], body["message"], args["notes"])
                break
            except jobs.Busy as exc:
                # A new message sent while the model still works interrupts it: the old request is told to stop and ends within moments.
                if attempt == 0:
                    nodes.stop_chat(body["conversation"])
                if attempt == 39:
                    return web.json_response({"ok": False, "reply": "", "status": str(exc)}, status=409)
                await asyncio.sleep(0.25)
        job.attach(loop, queue)
        push = job.push

        def work():
            try:
                done = threading.Event()
                if eng.ENGINE.model is None:
                    push({"kind": "status", "text": f"loading {args['engine_model']} (the first time downloads it)"})

                    def tick():             # the page sees the download and the loading move, not one line that looks stuck
                        while not done.wait(2):
                            st = eng.ENGINE.status()
                            if st["download"] or (st["loading"] and st["total"]):
                                push({"kind": "status", "text": f"downloading: {st['downloaded'] / 2 ** 30:.1f}" + (f" of {st['total'] / 2 ** 30:.1f}" if st["total"] else "") + " GB"})
                            elif st["loading"]:
                                push({"kind": "status", "text": st["loading"]["message"]})
                    threading.Thread(target=tick, daemon=True, name="funui-engine-status").start()
                try:
                    result = nodes.chat_reply(body["conversation"], body["message"], on_event=push, **args)
                finally:
                    done.set()
            except Exception as exc:                                # noqa: BLE001 -- the stream must end with a result
                result = {"ok": False, "reply": "", "status": str(exc)}
            job.finish(result)
        loop.run_in_executor(None, work)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        await resp.prepare(req)
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                await resp.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                if ev.get("kind") == "result":
                    job.seen = True
        except (ConnectionResetError, asyncio.CancelledError) as gone:
            job.detach(loop, queue)                                  # the request goes on without the page; the next page attaches to it
            if isinstance(gone, ConnectionResetError):
                return resp                                          # not an error: the page left
            raise
        await resp.write_eof()
        return resp

    @table.get(base + "/chat_attach")
    async def _chat_attach(req):
        """Follow a request that is still running (or finished while no page was looking): `?conversation=`. Server-sent events, the same as chat_stream,
        starting with {"kind": "begin", "message", "notes", "seconds"} and everything written so far. {"running": false} when there is nothing to follow."""
        import asyncio
        import json
        from . import jobs
        job = jobs.waiting(req.rel_url.query.get("conversation"))
        if job is None:
            return web.json_response({"running": False})
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()
        backlog = job.attach(loop, queue)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        await resp.prepare(req)
        send = lambda ev: resp.write(b"data: " + json.dumps(ev).encode() + b"\n\n")      # noqa: E731
        try:
            await send({"kind": "begin", "message": job.message, "notes": job.notes, "seconds": int(time.time() - job.started)})
            for ev in backlog:
                await send(ev)
                if ev.get("kind") == "result":
                    job.seen = True
            while not job.done or not queue.empty():
                try:
                    ev = await asyncio.wait_for(queue.get(), 30)
                except asyncio.TimeoutError:
                    await resp.write(b": waiting\n\n")
                    continue
                if ev is None:
                    break
                await send(ev)
                if ev.get("kind") == "result":
                    job.seen = True
        except (ConnectionResetError, asyncio.CancelledError) as gone:
            job.detach(loop, queue)
            if isinstance(gone, ConnectionResetError):
                return resp
            raise
        job.detach(loop, queue)
        await resp.write_eof()
        return resp

    @table.get(base + "/chat_state")
    async def _chat_state(req):
        """Whether a request of `?conversation=` is running, and how many questions it waits with: {"running", "questions"}."""
        from . import jobs
        return web.json_response(jobs.state(req.rel_url.query.get("conversation")))

    @table.post(base + "/chat_stop")
    async def _chat_stop(req):
        """Stop what the model is doing for a conversation: {"conversation"}. The stream of that request ends with a "stopped" result."""
        from . import nodes
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not str(body.get("conversation") or "").strip():
            return web.json_response({"ok": False}, status=400)
        return web.json_response({"ok": nodes.stop_chat(body["conversation"])})

    @table.post(base + "/chat_clear")
    async def _chat_clear(req):
        """Forget a conversation on the server (its turns, its job, its running request): {"conversation"}."""
        from . import nodes
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not str(body.get("conversation") or "").strip():
            return web.json_response({"ok": False}, status=400)
        return web.json_response({"ok": True, "had": nodes.clear_chat(body["conversation"])})

    @table.post(base + "/edit_decision")
    async def _edit_decision(req):
        """The person's answer to a change the model proposed: {"id", "allow"}, with "failed", or "told", "scenes" and "timeline", as in rules.decide."""
        from . import rules
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not body.get("id"):
            return web.json_response({"ok": False}, status=400)
        return web.json_response({"ok": rules.decide(body["id"], body.get("allow") is True, body.get("failed") or "", body.get("told") or "", body.get("scenes"), body.get("timeline"))})

    @table.post(base + "/briefing_answer")
    async def _briefing_answer(req):
        """The person's answer to the question before a rewrite: {"id", "text"}; no text is Cancel."""
        from . import briefing
        try:
            body = await req.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not body.get("id"):
            return web.json_response({"ok": False}, status=400)
        return web.json_response({"ok": briefing.answer(body["id"], str(body.get("text") or "")[:4000])})

    @table.get(base + "/engine")
    async def _engine_status(_req):
        """Where the engine model is: idle, downloading (with bytes), loading, ready or error."""
        from . import engine as eng
        return web.json_response(eng.ENGINE.status())

    @table.post(base + "/engine/load")
    async def _engine_load(req):
        """Download (once) and load the engine model in the background: {"source": "owner/name" or a folder}."""
        from . import engine as eng
        try:
            body = await req.json()
        except ValueError:
            body = None
        source = str((body or {}).get("source") or "").strip() if isinstance(body, dict) else ""
        if not source:
            return web.json_response({"ok": False, "status": "an engine model is needed"}, status=400)
        started = eng.ENGINE.load_async(source, str((body or {}).get("precision") or "auto"))
        return web.json_response({"ok": True, "started": started, **eng.ENGINE.status()})

    @table.post(base + "/engine/allow_install")
    async def _engine_allow_install(req):
        """The person said yes to what a load asked to install: from now on this backend may install it, and the load starts again."""
        from . import engine as eng, gguf
        gguf.ALLOWED.set()
        wanted = eng.ENGINE.install_needed or {}
        eng.ENGINE.install_needed = None
        started = bool(wanted.get("source")) and eng.ENGINE.load_async(wanted["source"], wanted.get("precision") or "auto")
        return web.json_response({"ok": True, "started": started, **eng.ENGINE.status()})

    @table.post(base + "/engine/download")
    async def _engine_download(req):
        """Download a model's files only, without loading it into memory: {"source": "owner/name::file.gguf|..."}."""
        from . import engine as eng
        try:
            body = await req.json()
        except ValueError:
            body = None
        source = str((body or {}).get("source") or "").strip() if isinstance(body, dict) else ""
        if not source:
            return web.json_response({"ok": False, "status": "an engine model is needed"}, status=400)
        started = eng.ENGINE.download_async(source)
        return web.json_response({"ok": True, "started": started, **eng.ENGINE.status()})

    @table.get(base + "/engine/files")
    async def _engine_files(req):
        """The weight files of a Hugging Face repo with their sizes, so one of them can be picked: ?repo=owner/name."""
        import asyncio
        import re
        repo = req.rel_url.query.get("repo", "").strip()
        if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", repo):
            return web.json_response({"files": [], "why": "write the repo as owner/name"})

        def look():
            from huggingface_hub import HfApi
            info = HfApi().model_info(repo, files_metadata=True)
            return [{"name": s.rfilename, "size": s.size or 0} for s in info.siblings if s.rfilename.endswith((".safetensors", ".gguf"))]
        try:
            return web.json_response({"files": await asyncio.get_running_loop().run_in_executor(None, look), "why": ""})
        except Exception as exc:                                    # noqa: BLE001 -- said in the panel
            return web.json_response({"files": [], "why": f"could not read {repo}: {exc}"})

    @table.get(base + "/engine/live")
    async def _engine_live(_req):
        """What the engine is writing now (or wrote last): {id, kind, label, thinking, answer, status, done}. The tabs poll it to show a rewrite as it forms."""
        from . import engine as eng
        return web.json_response(eng.LIVE.read())

    @table.get(base + "/engine/models")
    async def _engine_models(_req):
        """The models the engine downloaded, with their sizes."""
        import asyncio
        from . import engine as eng
        return web.json_response({"models": await asyncio.get_running_loop().run_in_executor(None, eng.ENGINE.downloads)})

    @table.post(base + "/engine/delete")
    async def _engine_delete(req):
        """Remove one downloaded model: {"name": folder name from /engine/models}."""
        import asyncio
        from . import engine as eng
        try:
            body = await req.json()
        except ValueError:
            body = None
        try:
            await asyncio.get_running_loop().run_in_executor(None, eng.ENGINE.delete, str((body or {}).get("name") or "") if isinstance(body, dict) else "")
        except (ValueError, OSError) as exc:
            return web.json_response({"ok": False, "status": str(exc)}, status=400)
        return web.json_response({"ok": True})

    @table.post(base + "/engine/unload")
    async def _engine_unload(_req):
        from . import engine as eng
        try:
            await asyncio.get_running_loop().run_in_executor(None, eng.ENGINE.unload)
        except ValueError as exc:
            return web.json_response({"ok": False, "status": str(exc)}, status=400)
        return web.json_response(eng.ENGINE.status())

    @table.get(base + "/encoders")
    async def _encoders(_req):
        """Text encoder files the Enhance panel can offer (read fresh: files come and go), ."""
        from backend import datadir
        return web.json_response({"files": datadir.encoder_files()})


def routes():
    table = _Table()
    _routes(table, "", web)
    return "conditioning_prompt_enhancer", table.rows
