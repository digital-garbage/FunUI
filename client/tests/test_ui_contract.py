"""Every module call the screens make has something on the backend (or the client) that answers it.

The screens are read as text: each `/api/m/<module>/<path>` they name. A call is answered when the client serves it
itself (the preview tools, taste) or a feature module on the backend declares the route. `NOT_YET` is the list still
unanswered; it may only shrink, and the test fails when an entry is answered (so it is struck from the list) or when
a new call has nothing behind it.
"""
import re
from pathlib import Path

from backend import modules

UI = Path(__file__).resolve().parents[2] / "app" / "ui"
LOCAL = ("render", "taste", "refsheet", "interpolate", "training_lora", "block_influence", "phrase_probe")                       # served by the client itself

UNDER_UI_NAME = ("conditioning_shot_camera", "block_map")       # a backend module's screens, answered by the client from the memory kept on this computer

NOT_YET = {
}


def ui_calls():
    found = {}
    for path in UI.rglob("*.js"):
        if "tests" in path.parts:
            continue
        for m in re.finditer(r"/api/m/([a-z0-9_]+)((?:/[A-Za-z0-9_]+)*)", path.read_text(encoding="utf-8")):
            found.setdefault(m.group(1), set()).add(m.group(2).lstrip("/"))
    return found


def served():
    out = {}
    from backend import system_routes
    for _method, path, _h in [*modules.module_routes(), *system_routes.routes()]:
        _, _, _, mid, *rest = path.split("/")
        out.setdefault(mid, set()).add("/".join(rest))
    return out


def test_every_screen_call_has_an_answer_or_is_on_the_list():
    have, calls, missing = served(), ui_calls(), {}
    for mid, subs in calls.items():
        if mid in LOCAL or mid in UNDER_UI_NAME or mid == "x":      # "x" is a made-up name in the screens' own examples
            continue
        gone = {s for s in subs if s not in have.get(mid, set())}
        if gone:
            missing[mid] = gone
    assert missing == NOT_YET


def test_client_served_screens_are_listed():
    """A screen the client answers itself and no backend module provides (the Taste page: keys and Clear saved ratings) must be
    listed by /api/modules, or the settings page hides it."""
    from client import web
    import engine.modules as mods
    from pathlib import Path
    engine = {p.name for p in Path(mods.__file__).parent.iterdir() if p.is_dir()}
    assert {m for m in LOCAL if m not in engine} <= set(web.LOCAL_SCREENS)
