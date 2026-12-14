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


def test_the_memory_is_answered_on_the_persons_computer_not_by_the_backend():
    served = {(m, p) for m, p, _h in modules.module_routes()}
    assert not any("conditioning_shot_camera" in p for _m, p in served)


def test_a_run_works_on_the_memory_it_was_sent_with_and_hands_back_what_it_changed(tmp_path):
    from engine.modules.shot_camera import client, memory
    memory.set_path(tmp_path / "local" / "focus_memory.json")
    try:
        sent = {"seen": {"dog": 5}, "prompts": 5, "hashes": ["a"]}
        with memory.using(sent) as journal:
            memory.observe("hash-new", ["cat", "dog"], "")
            memory.record_run("job1", {"views": [], "arms": [], "text": None})
            inside = memory._read()
        assert inside["seen"]["cat"] == 1 and inside["seen"]["dog"] == 6 and "job1" in inside["runs"]
        assert not (tmp_path / "local").exists(), "a backend run writes nothing to disk"
        assert [c for c, _a in journal] == ["observe", "record_run"]
        import json, numpy as np
        raw = np.frombuffer(json.dumps(journal).encode(), dtype=np.uint8)
        client.received("job1", {"journal": raw})
        mine = memory._read()
        assert mine["seen"] == {"cat": 1, "dog": 1} and "job1" in mine["runs"]
    finally:
        memory.set_path(None)
