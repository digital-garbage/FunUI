"""The prompt enhancer on the backend: the rewrite at the prepare station, and the module's screen calls."""

import logging

from . import nodes

log = logging.getLogger(__name__)
ROUTE_KEYS = ()
_NO_CANCEL = lambda: None            # noqa: E731
_NO_JOB = lambda: ""                 # noqa: E731


def unavailable():
    try:
        import transformers  # noqa: F401
    except ImportError:
        pass                     # GGUF and ternary models need no transformers; the engine says what a model lacks
    return None


def routes():
    from . import routes as r
    return r.routes()


def prepare(run) -> None:
    from .nodes import enhance_prompt
    text = str(run.values.get("prompt") or "")
    if not text.strip():
        return
    settings = {k: v for k, v in run.settings.items() if k != "text"}
    nodes.CANCEL = run.ctx.check_cancel
    nodes.LOCAL = dict(run.learned or {})
    nodes.JOB = lambda: getattr(run.ctx, "job_id", "")

    def send(event, data):                                       # the question reaches the page on the job's own record
        if event == "funui.briefing":
            run.ctx.briefing({"id": data["id"], "question": data["question"]})
        elif event == "funui.briefing_done":
            run.ctx.briefing(None)
    nodes.SEND = send
    run.values["_pictures"] = None
    try:
        out, status = enhance_prompt(text, **settings, **_pictures(run))
    except Exception as exc:                                      # noqa: BLE001 -- the prompt must still go through
        from backend.jobs import Cancelled
        if isinstance(exc, Cancelled):
            raise
        run.note(f"could not rewrite: {exc}; the prompt was used as typed")
        return
    finally:
        nodes.CANCEL, nodes.SEND, nodes.JOB, nodes.LOCAL = _NO_CANCEL, None, _NO_JOB, None       # this job is over: a later chat or Helper request is not its business
    run.values["prompt"] = out
    run.note(status if out == text else f"rewrote the prompt ({status})")


def _pictures(run) -> dict:
    """The pictures the job carries, for a model that sees them (the first four)."""
    media = run.values.get("media") or {}
    out = {}
    names = ("image", "image_2", "image_3", "image_4")
    for name, item in zip(names, [m for role in ("source_image", *[f"reference_{n}" for n in range(1, 10)]) for m in (media.get(role) or [])[:1]]):
        from backend import pictures
        out[name] = pictures.load(run.ctx.assets.path(item["sha256"]))
    return out
