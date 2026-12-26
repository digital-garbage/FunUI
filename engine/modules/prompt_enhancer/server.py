"""The prompt enhancer on the backend: the rewrite at the prepare station, and the module's screen calls."""

import logging
import re

from . import nodes

log = logging.getLogger(__name__)
ROUTE_KEYS = ()
_NO_CANCEL = lambda: None            # noqa: E731
_NO_JOB = lambda: ""                 # noqa: E731


def routes():
    from . import routes as r
    return r.routes()


def prepare(run) -> None:
    from .nodes import enhance_prompt
    text = str(run.values.get("prompt") or "")
    if not text.strip():
        if run.settings.get("enabled"):
            run.note("the scene has no text, so there was nothing to rewrite")
        return
    settings = {k: v for k, v in run.settings.items() if k != "text"}
    for name, said in (("video_length", length_text(run.values)), ("aspect_ratio", aspect_text(run.values))):
        if said and not str(settings.get(name) or "").strip():                   # the VIDEO_LENGTH and ASPECT_RATIO macros: from this run, unless the person typed their own
            settings[name] = said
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
    settings = {k: v for k, v in settings.items() if k not in ("use_comfy", "encoder_family", "revision_prompt")}       # older projects saved them
    if settings.get("enabled"):
        log.info("Prompt enhancer: rewriting the prompt")
    try:
        out, status = enhance_prompt(text, **{**settings, "kind": _kind(run)}, image=_pictures(run) if settings.get("enabled") and settings.get("use_image", True) else None, markup=_reads_markup(run))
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


def _kind(run) -> str:
    from .enhance import kind_of
    model = getattr(run.ctx, "model", None)
    media = run.values.get("media") or {}
    has_picture = any(media.get(role) for role in media if role == "source_image" or re.fullmatch(r"reference_\d+", role))
    return kind_of(model.outputs, model.traits, has_picture) if model else "video"


def length_text(values: dict) -> str:
    """'5.0 seconds (121 frames at 24 fps)' for a video run; '' for a picture."""
    seconds, frames, fps = values.get("seconds"), values.get("frames"), values.get("fps")
    if not seconds or not frames or not fps:
        return ""
    return f"{seconds:.1f} seconds ({int(frames)} frames at {fps:g} fps)"


def aspect_text(values: dict) -> str:
    """'16:9 landscape' from the size this run is made at."""
    from math import gcd
    w, h = values.get("width"), values.get("height")
    if not isinstance(w, int) or not isinstance(h, int) or w <= 0 or h <= 0:
        return ""
    g = gcd(w, h)
    a, b = w // g, h // g
    if max(a, b) > 32:                                        # an odd size has no tidy ratio: the nearest simple one is told
        best = min(((x, y) for x in range(1, 33) for y in range(1, 33)), key=lambda t: (abs(t[0] / t[1] - w / h), t[0] + t[1]))
        a, b = best
    return f"{a}:{b} {'landscape' if w > h else 'portrait' if h > w else 'square'}"


def _reads_markup(run) -> bool:
    """Whether a module of this run reads (word:1.5) and [a|b]; without one they are plain text."""
    return any(module == "prompt_markup" for _station, module, *_rest in getattr(getattr(run.ctx, "stations", None), "steps", ()))


def _pictures(run) -> list:
    """The pictures the job carries, for a model that sees them; clips and sounds are left out. None when there is no picture.
    The pictures a clip passes through stand between its first and its last frame, in order of time.
    Reference pictures go before a first and a last frame: a clip that has any is described from those alone, numbered as its prompt numbers them.
    A model that makes pictures counts the picture to edit as its first one, so there all of them are shown.
    The previous scene's last frame comes after the scene's own when the person wants it shown, as the video model counts it, and is left out when not."""
    from PIL import UnidentifiedImageError

    from backend import pictures
    media = run.values.get("media") or {}
    guides = sorted((r for r in media if re.fullmatch(r"guide_\d+", r) and media[r]), key=lambda r: media[r][0].get("at") or 0)
    frames, references = ["source_image", *guides, "last_image"], sorted((r for r in media if re.fullmatch(r"reference_\d+", r)), key=lambda r: int(r.rsplit("_", 1)[1]))
    carried = [r for r in references if (media.get(r) or [{}])[0].get("carried") is True]

    def load(roles):
        out = []
        for item in [m for role in roles for m in (media.get(role) or [])[:1]]:
            try:
                out.append(pictures.load(run.ctx.assets.path(item["sha256"])))
            except UnidentifiedImageError:                    # a clip or a sound
                continue
        return out
    own = load([r for r in references if r not in carried])
    return (load(frames) if not own or not run.values.get("frames") else []) + own + (load(carried) if run.settings.get("last_frame") is True else []) or None
