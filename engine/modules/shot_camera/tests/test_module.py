"""The module as the backend runs it: declaration, station function, and the routes the screens call."""
import types

from backend import modules
from backend.modules import ModuleRun
from engine.modules.shot_camera import server

PROMPT = ("Two friends in a loft. [Shot 1] <Subject 1> waves <Subject 1>'s hand at <Subject 2>. "
          "[Shot 2] <Subject 2> smiles at <Subject 1>. [Shot 3] <Subject 1> walks to the window.")


def run(settings, values, learned=None):
    return ModuleRun("shot_camera", settings, types.SimpleNamespace(), types.SimpleNamespace(job_id=None), values=values, learned=learned or {})


def test_the_backend_offers_it_and_the_model_can_use_it():
    found = modules.feature_modules()
    assert "shot_camera" in found
    from shared.contract import validate_model
    from engine.models import h3
    assert "shot_prompts" in h3.TRAITS


def test_it_writes_cuts_and_views_into_the_prompt_and_says_so():
    values = {"prompt": PROMPT, "seconds": 5.0}
    r = run({"enabled": True, "shot_cuts": True, "shot_views": True, "shot_views_chance": 1.0}, values)
    server.prepare(r)
    assert values["prompt"] != PROMPT and "00:" in values["prompt"] and r.notes


def test_off_or_without_shots_the_prompt_is_untouched():
    for settings, prompt in (({"enabled": True}, PROMPT), ({"enabled": True, "shot_cuts": True}, "A plain prompt without shots.")):
        values = {"prompt": prompt, "seconds": 5.0}
        server.prepare(run(settings, values))
        assert values["prompt"] == prompt


def test_the_screen_calls_are_answered():
    served = {(m, p) for m, p, _h in modules.module_routes()}
    for call in (("GET", "/api/m/conditioning_shot_camera/memory"), ("POST", "/api/m/conditioning_shot_camera/forget")):
        assert call in served
