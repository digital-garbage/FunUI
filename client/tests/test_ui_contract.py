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
LOCAL = ("render", "taste")                       # served by the client itself

NOT_YET = {
    "block_influence": {"clear", "enabled", "export", "groups", "status"},
    "block_map": {"clear", "enabled", "status"},
    "conditioning_prompt_enhancer": {"briefing_answer", "chat", "chat_attach", "chat_clear", "chat_stop", "chat_stream",
                                     "defaults", "edit_decision", "encoders", "engine", "engine/delete", "engine/download",
                                     "engine/files", "engine/live", "engine/load", "engine/models", "engine/unload", "runs"},
    "conditioning_shot_camera": {"forget", "memory"},
    "interpolate": {"frame_generation", "jobs", "run"},
    "loader_diffusion_model": {"torch", "veda", "veda/download"},
    "refsheet": {"make"},
    "training_lora": {""},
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
    for _method, path, _h in modules.module_routes():
        _, _, _, mid, *rest = path.split("/")
        out.setdefault(mid, set()).add("/".join(rest))
    return out


def test_every_screen_call_has_an_answer_or_is_on_the_list():
    have, calls, missing = served(), ui_calls(), {}
    for mid, subs in calls.items():
        if mid in LOCAL or mid == "x":      # "x" is a made-up name in the screens' own examples
            continue
        gone = {s for s in subs if s not in have.get(mid, set())}
        if gone:
            missing[mid] = gone
    assert missing == NOT_YET
