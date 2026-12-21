"""A v5 project's saved pipeline (built by v5's own preset code, with a person's edits on top) comes across into v6 stations."""
import json
from pathlib import Path

from client import stations, v5
from client.tests.test_stations_and_runs import CAPS

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "v5_h3_project.json").read_text())["models"]["slots"]
H3_FILES = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
            (("h3-dit.safetensors", "denoiser", "b"), ("h3-te.safetensors", "text_encoder", "c"),
             ("h3-video-vae.safetensors", "vae", "d"), ("h3-audio-vae.safetensors", "vae", "e"))]
CAPS_H3 = dict(CAPS, models=CAPS["models"] + H3_FILES,
               families={**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["video_stream", "audio_stream", "stages", "references", "start_picture", "negative_prompt"]}})


def test_a_v5_pipeline_is_recognised_and_a_v6_one_is_not():
    assert v5.is_v5(FIXTURE)
    assert not v5.is_v5(stations.slots_for("h3", CAPS_H3))
    assert not v5.is_v5([])


def test_the_values_a_person_set_in_v5_land_in_the_v6_stations():
    slots, notes = v5.from_v5(FIXTURE, CAPS_H3)
    by = {s["id"]: s["inputs"] for s in slots}
    assert by["model"]["family"] == "h3" and by["model"]["denoiser"] == "h3-dit.safetensors" and by["model"]["text_encoder"] == "h3-te.safetensors"
    assert by["prompt"]["text"] == "a red fox in snow" and by["prompt"]["negative"] == "blurry"
    assert (by["size"]["width"], by["size"]["height"], by["size"]["resolution_basis"]) == (1024, 1024, "long")
    assert by["sampling"]["steps"] == 8 and by["sampling"]["seed"] == 42
    assert by["reference_1"]["media_id"] == "aaaabbbbcccc" and by["source_image"]["media_id"] == "ddddeeeeffff"
    tree = stations.tree_of(slots)
    assert tree["two_stage"]["size"] == 0.6 and tree["two_stage"]["steps"] == 4 and tree["two_stage"]["enabled"] is True
    assert tree["sharpness"] == {"enabled": True, "amount": 0.5} and "_off" in tree
    assert any("no_such_v5_module" in n for n in notes)                      # a v5 module this version lacks is said, not dropped silently


def test_the_converted_pipeline_makes_a_request(tmp_path, monkeypatch):
    from core import media
    (tmp_path / "a.png").write_bytes(b"a picture")
    monkeypatch.setattr(media, "path_for", lambda mid: tmp_path / "a.png")
    slots, _ = v5.from_v5(FIXTURE, CAPS_H3)
    answer = stations.plan(slots, CAPS_H3)
    assert answer["queueable"], answer["incomplete"]
    m = answer["prompt"]
    assert m["inputs"]["prompt"] == "a red fox in snow" and m["seed"] == 42 and m["sampling"]["steps"] == 8
    assert "two_stage" in [p["module"] for p in m["plan"]] and "sharpness" in [p["module"] for p in m["plan"]]


def test_a_file_the_backend_lacks_is_said():
    caps = dict(CAPS_H3, models=CAPS["models"])
    slots, notes = v5.from_v5(FIXTURE, caps)
    assert any("h3-dit.safetensors" in n for n in notes)


def test_a_modules_own_switch_on_its_v5_node_comes_across():
    import copy
    slots = copy.deepcopy(FIXTURE)
    next(s for s in slots if s.get("node") == "FunUIEnhancePrompt")["inputs"]["enabled"] = True
    converted, _ = v5.from_v5(slots, CAPS_H3)
    assert stations.tree_of(converted)["prompt_enhancer"]["enabled"] is True
