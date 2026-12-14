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
    learned = run.learned or {}
    data = (learned.get("maps") or {}).get(str(n)) if run.settings.get("follow", True) else None          # the maps are kept on the person's computer
    if data:
        try:
            view = measure.MapView(data)
            state.block_map = view
            used = [f"{k}: " + ("flat, no effect" if view.flat(k) else "in use") for k in measure.KINDS if view.has(k)]
            run.note(f"following the saved map of {n} blocks ({', '.join(used)})")
        except (KeyError, TypeError, ValueError):
            run.note("the saved map for this model is unreadable and is not used")
    if not learned.get("profile"):
        return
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
        import json
        import torch
        if res is None:
            why = "the profile run measured nothing: the model's picture could not be read"
            run.capture("problem", torch.frombuffer(bytearray(why.encode("utf-8")), dtype=torch.uint8))
            run.note("inactive: " + why)
            return
        run.capture("map", torch.frombuffer(bytearray(json.dumps(res).encode("utf-8")), dtype=torch.uint8))
        run.note(f"profile of {n} blocks done: it is saved on your computer, the switch turns off, and later runs follow it")

    hooks.add("step_after", finished)
    run.note("profiling blocks on this run (switched on in Settings > Refinement & Taste)")


def routes():
    return "block_map", []          # the maps, the switch and their screens are answered on the person's computer (client/blockmap_routes.py)
