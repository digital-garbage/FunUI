"""Block map on the server: follow the saved map of this model, or profile the model on this run when the switch is on."""

from . import measure


def block_count(model) -> int:
    for part in ("denoiser", "transformer", "dit"):
        blocks = getattr(getattr(model, part, None), "blocks", None)
        if blocks is not None:
            return len(blocks)
    return 0


def sample(run) -> None:
    hooks = run.hooks
    state = hooks.state
    n = block_count(run.model)
    state.block_map = None
    if n == 0:
        run.note("this model has no blocks to map")
        return
    data = measure.load(n) if run.settings.get("follow", True) else None
    if data:
        try:
            view = measure.MapView(data)
            state.block_map = view
            used = [f"{k}: " + ("flat, no effect" if view.flat(k) else "in use") for k in measure.KINDS if view.has(k)]
            run.note(f"following the saved map of {n} blocks ({', '.join(used)})")
        except (KeyError, TypeError, ValueError):
            run.note("the saved map for this model is unreadable and is not used")
    if not measure.enabled():
        measure.problem = None
        return
    measure.problem = None
    live = measure.Probe(n)
    hooks.add("attention", measure.attention_hook(live))
    hooks.add("block", measure.block_hook(live, lambda: state.payload))

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing or live.kind is not None:
            return out
        point = measure.point_of(state.step, state.steps)
        if point is None or point in live.done:
            return out
        live.done.add(point)
        video, _rebuild = state.video_of(out)
        live.size = [int(video.shape[-2]), int(video.shape[-1])]
        if point == min(live.done):
            run.note(f"profiling: {2 * len(measure.groups(n))} extra model calls on each of {len(measure.POINTS)} steps")
        state.probing = True
        try:
            for kind in measure.KINDS:
                for g, span in enumerate(measure.groups(n)):
                    live.kind, live.group = kind, span
                    try:
                        probed = state.video_of(call(x, sigma, *rest))[0]
                        live.cells[(kind, g, point)] = measure.response(video, probed)
                    except (RuntimeError, ValueError) as exc:           # a probe never costs the step
                        run.note(f"a probe pass failed ({type(exc).__name__}: {exc}); that cell is not measured")
                    finally:
                        live.kind = None
        finally:
            state.probing = False
        return out

    hooks.add("model_call", model_call)

    def finished(i, x, denoised):
        if i + 1 < state.steps:
            return
        res = measure.result(live)
        if res is None:
            measure.problem = "the profile run measured nothing: the model's picture could not be read"
            run.note("inactive: " + measure.problem)
            return
        measure.save(res)
        measure.set_enabled(False)                      # one profile per switch: later runs follow the map, they do not redo it
        run.note(f"profile of {n} blocks saved and the switch turned off; later runs follow it")

    hooks.add("step_after", finished)
    run.note("profiling blocks on this run (switched on in Settings > Refinement & Taste)")


def routes():
    from aiohttp import web

    def view():
        folder = measure.folder()
        return {"enabled": measure.enabled(), "problem": measure.problem,
                "maps": sorted(p.name for p in folder.glob("*_blocks.json")) if folder.exists() else []}

    async def status(_req):
        return web.json_response(view())

    async def enabled(req):
        try:
            body = await req.json()
        except Exception:                                 # noqa: BLE001
            body = {}
        measure.set_enabled((body or {}).get("enabled") is True)
        return web.json_response(view())

    async def clear(_req):
        measure.clear()
        return web.json_response(view())

    async def export(req):
        try:
            data = measure.load(int(req.match_info["blocks"]))
        except ValueError:
            data = None
        if data is None:
            return web.json_response({"why": "no map for that block count"}, status=404)
        return web.json_response(data, headers={"Content-Disposition": 'attachment; filename="block_map.json"'})

    return "block_map", [("GET", "/status", status), ("POST", "/enabled", enabled), ("POST", "/clear", clear), ("GET", "/export/{blocks}", export)]
