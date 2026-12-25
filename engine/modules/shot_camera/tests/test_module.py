"""The module as the backend runs it: declaration, station function, and the routes the screens call."""
import types

import pytest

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


def test_no_options_or_single_shot_cut_times_leave_prompt_untouched():
    for settings, prompt in (({"enabled": True}, PROMPT), ({"enabled": True, "shot_cuts": True}, "A plain prompt without shots.")):
        values = {"prompt": prompt, "seconds": 5.0}
        server.prepare(run(settings, values))
        assert values["prompt"] == prompt


def test_the_memory_is_answered_on_the_persons_computer_not_by_the_backend():
    served = {(m, p) for m, p, _h in modules.module_routes()}
    assert not any("conditioning_shot_camera" in p for _m, p in served)


def test_a_run_works_on_the_memory_it_was_sent_with_and_hands_back_what_it_changed(tmp_path, monkeypatch):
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
        from client import taste
        monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
        client.received("job1", {"journal": raw}, "fox")
        def mine(key="fox"):
            with client.memory(key) as held:
                return held._read()
        assert mine()["seen"] == {"cat": 1, "dog": 1} and "job1" in mine()["runs"] and mine("default") == {}
        taste.set_frozen("fox", True)
        client.received("job2", {"journal": raw}, "fox")
        client.rate("job1", "liked")
        assert "rated" not in mine() and "job2" not in mine()["runs"], "a frozen key learns nothing"
        taste.set_frozen("fox", False)
        client.rate("job1", "liked")
        assert mine()["rated"] == {"job1": 1}
        assert [k["kind"] for k in taste.key_kinds("fox")] == ["shot_camera"]
        taste.clear_kind("fox", "shot_camera")
        assert mine() == {}
    finally:
        memory.set_path(None)


def test_the_memory_kept_beside_the_keys_moves_into_the_default_one(tmp_path, monkeypatch):
    from client import taste
    from engine.modules.shot_camera import client
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    (tmp_path / "shot_camera").mkdir()
    (tmp_path / "shot_camera" / "focus_memory.json").write_text('{"seen": {"dog": 5}}')
    client.bring_up_to_date()
    client.bring_up_to_date()
    with client.memory("default") as held:
        assert held._read()["seen"] == {"dog": 5}


def test_editor_switch_reaches_prepare_and_normal_log(monkeypatch, caplog):
    import json
    import logging
    from backend.runner import model_families
    from client import runs, stations
    from core import log, log_policy

    installed = modules.feature_modules()
    caps = {"backend_version": "6.0.0", "modules": sorted(installed),
            "families": {"h3": model_families()["h3"][0].to_public()},
            "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                       (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}
    card = next(m for m in stations.ui_manifest(caps)["modules"] if m["title"] == "Movement infusion")
    slots, _ = stations.apply_inputs(stations.slots_for("h3", caps), {"prompt": {"text": PROMPT}})
    settings = next(s for s in slots if s.get("hidden"))["inputs"]
    tree = {card["id"]: {"enabled": True, "shot_cuts": True}, "shot_camera": {"enabled": False}}
    settings["settings"] = json.dumps(tree)
    job = modules.Stations(stations.plan(slots, caps)["prompt"], installed)
    monkeypatch.setattr(log_policy, "xverbose", False)
    logged = []
    monkeypatch.setattr(log, "info", lambda source, text: logged.append((source, text)))
    values = {"prompt": PROMPT, "seconds": 5.0}
    with caplog.at_level(logging.INFO, logger="backend.modules"):
        job.join("prepare", None, None, values=values)
    assert "00:" in values["prompt"]
    assert "Camera applied," in caplog.text
    runs._log_notes(job.notes)
    assert len(logged) == 1 and logged[0][0] == "FunUI Movement infusion"
    assert logged[0][1].startswith("Camera applied,")
    for off in ({"camera": True}, {"modules": [card["id"]]}):
        settings["settings"] = json.dumps({**tree, "_off": off})
        assert all(s["module"] != "shot_camera" for s in stations.plan(slots, caps)["prompt"]["plan"])


def test_normal_camera_status_explains_silent_paths():
    from core import log_policy
    for settings, prompt, reason in [
        ({}, PROMPT, "no camera options"),
        ({"shot_views": True}, "  ", "empty prompt"),
        ({"shot_views": True, "shot_views_chance": 0.0}, PROMPT, "Camera unchanged"),
    ]:
        r = run({"enabled": True, **settings}, {"prompt": prompt})
        server.prepare(r)
        report, = filter(log_policy.generation_report, r.notes)
        assert reason in report and not log_policy.steering_report(report)
        assert r.values["prompt"] == prompt


def test_plain_prompt_uses_single_shot_and_records_camera_choice():
    text = "A cyclist rides past a lighthouse."
    settings = {"enabled": True, "shot_views": True, "shot_views_chance": 1.0}
    for prompt in (text, "[Shot 1] " + text):
        r = run(settings, {"prompt": prompt})
        r.ctx.job_id = "synthetic"
        r.captures = {}
        server.prepare(r)
        assert r.values["prompt"] != prompt and text in r.values["prompt"]
        assert r.values["prompt"].count("[Shot 1]") == 1
        assert "journal" in r.captures["shot_camera"]
        assert r.notes[0].startswith("Camera applied,") and text not in r.notes[0]


def test_plain_prompt_missed_draw_does_not_change_encoder_input():
    text = "  A cyclist rides past a lighthouse.  "
    r = run({"enabled": True, "shot_views": True, "shot_views_chance": 0.0}, {"prompt": text})
    server.prepare(r)
    assert r.values["prompt"] == text
    assert r.notes[0].startswith("Camera unchanged, single implicit shot")


def test_plain_camera_move_reports_missing_model_and_uses_word_rules(monkeypatch):
    engine = server.engine
    monkeypatch.setattr(engine.addons, "enabled", lambda _: False)
    monkeypatch.setattr(engine, "find_spec", lambda name: name == "spacy" or None)
    r = run({"camera_moves": True, "camera_moves_chance": 1.0}, {"prompt": "A cyclist passes the lighthouse."})
    server.prepare(r)
    assert "Camera applied," in r.notes[0]
    assert "word rules (en_core_web_sm missing)" in r.notes[0]
    assert "lighthouse" not in r.notes[0]


def test_cached_spacy_failure_visible_on_every_run(monkeypatch):
    engine = server.engine
    monkeypatch.setattr(engine.addons, "enabled", lambda _: True)
    monkeypatch.setattr(engine, "_nlp", None)
    monkeypatch.setattr(engine, "_tried", True)
    monkeypatch.setattr(engine, "_load_error", "spaCy load failed: OSError")
    for _ in range(2):
        r = run({"camera_moves": True}, {"prompt": "A cyclist passes the lighthouse."})
        server.prepare(r)
        assert "word rules (spaCy load failed: OSError)" in r.notes[0]


def moved(monkeypatch, text):
    """What Camera moves adds to `text` with the word rules, which work without the camera add-on."""
    monkeypatch.setattr(server.engine.addons, "enabled", lambda _: False)
    source = "[Shot 1] " + text
    out, _ = server.engine.add_camera_moves(source)
    assert out.startswith(source)
    return out[len(source):].strip()


@pytest.mark.parametrize("text, aims", [
    ("A woman opens the door and walks into the kitchen.", ["woman", "door", "kitchen"]),
    ("The man sits on a small red sofa while the dog runs.", ["man", "small red sofa", "dog"]),
    ("Waves hit the rocks while a gull circles the old lighthouse.", ["rocks", "gull", "old lighthouse"]),
    ("The city glows. A rusty gate opens slowly.", ["city", "rusty gate"]),
    ("A coffee cup stands beside a glass of water on the wooden table.", ["coffee cup", "glass of water", "wooden table"]),
    ("Anna lifts the lantern near the base of the tower.", ["lantern", "base of the tower"]),
])
def test_the_word_rules_name_things_and_never_a_verb_or_a_dangling_word(monkeypatch, text, aims):
    monkeypatch.setattr(server.engine.addons, "enabled", lambda _: False)
    assert [c[1] for c in server.engine.candidates(text)] == aims


@pytest.mark.parametrize("opening", [
    "The camera is static.", "Static camera.", "The camera is slowly panning left.", "The camera does not move.", "The camera doesn't move.",
    "Fixed camera.", "Locked-off shot.", "Slow pan across the room.", "The camera stays still.", "The camera remains fixed on a tripod.",
])
def test_a_shot_that_says_what_the_camera_does_gets_no_second_move(monkeypatch, opening):
    assert moved(monkeypatch, opening + " A man holds a red cup.") == ""


def test_a_shot_that_only_mentions_a_camera_still_gets_a_move(monkeypatch):
    assert moved(monkeypatch, "A cat looks at the camera and jumps on the rug.") == "The camera zooms in on the cat."


def test_a_name_in_the_prompt_never_becomes_a_subject_tag(monkeypatch):
    names = server.engine.NAMES
    for name in names:
        assert "<Subject" not in moved(monkeypatch, f"{name} lifts the lantern. A child watches {name}'s hand.")
    # beside real tags: the tag keeps its number and the name stays a name
    out = moved(monkeypatch, f"<Subject 1>'s hand rests on the rail while {names[0]} waits.")
    assert "<Subject 1>'s hand" in out and names[0] not in out
