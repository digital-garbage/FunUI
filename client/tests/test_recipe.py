"""A generated video carries the settings it was made with, and they come back onto the stations."""

import copy
import json
import subprocess
import types
from pathlib import Path

import pytest

from client import clip_tools, recipe, runs as runs_mod, stations
from client.tests.test_stations_and_runs import CAPS

FILES = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
         (("dit.safetensors", "denoiser", "b"), ("te.safetensors", "text_encoder", "c"), ("video_vae.safetensors", "vae", "d"), ("audio_vae.safetensors", "vae", "f"),
          ("style.safetensors", "lora", "e"))]
H3 = dict(CAPS, models=CAPS["models"] + FILES)


def _tree(slots):
    return json.loads(next(s for s in slots if s["id"] == "settings")["inputs"]["settings"])


def _made(caps=H3, tree=None, **inputs):
    slots, refused = stations.apply_inputs(stations.slots_for("h3", caps), {"prompt": {"text": "a red kite"}, **inputs})
    next(s for s in slots if s["id"] == "settings")["inputs"]["settings"] = json.dumps(tree or {})
    answer = stations.plan(slots, caps)
    assert not refused and answer["queueable"], answer["incomplete"]
    return slots, answer["prompt"]


def _clip(path, seconds=0.2):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=10:duration={seconds}", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True)
    return path


def test_the_recipe_says_what_ran_and_nothing_private():
    tree = {"few_step": {"enabled": False}, "clarity": {"enabled": True}, "taste": {"key": "my style"},
            "conditioning_prompt_enhancer": {"enabled": False}}
    _slots, manifest = _made(tree=tree, **{"module.lora": {"file_1": "style.safetensors", "strength_1": 0.7}, "module.prompt_enhancer": {"enabled": True, "instructions": "secret words"}}) \
        if any(s["id"] == "module.prompt_enhancer" for s in stations.slots_for("h3", H3)) else _made(tree=tree, **{"module.lora": {"file_1": "style.safetensors", "strength_1": 0.7}})
    r = recipe.of(manifest, H3, {"typed": {"text": "a red kite", "anchor": "", "other": 1}})
    assert r["files"]["denoiser"]["name"] == "dit.safetensors" and r["modules"]["lora"]["file_1"] == {"name": "style.safetensors", "sha256": "e" * 64}
    assert "clarity" in r["modules"] and "few_step" not in r["modules"] and r["typed"] == {"text": "a red kite", "anchor": ""}
    text = json.dumps(r)
    assert "secret words" not in text and "my style" not in text


def test_an_mp4_carries_it_and_not_a_frame_changes(tmp_path):
    clip = _clip(tmp_path / "a.mp4")
    before = clip.read_bytes()
    r = {"v": 1, "family": "h3", "prompt": "ünï " * 50}
    assert recipe.read(clip) is None
    assert recipe.write(clip, r) and recipe.read(clip) == r
    assert clip.read_bytes().startswith(before)
    assert not recipe.write(clip, {"family": "other"}) and recipe.read(clip) == r             # the first one stays
    shown = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-f", "null", "-"], capture_output=True, text=True)
    assert shown.returncode == 0 and shown.stderr == ""


def test_a_picture_carries_it(tmp_path):
    from PIL import Image
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8), "red").save(path)
    assert recipe.write(path, {"family": "sd15", "prompt": "é"}) and recipe.read(path)["prompt"] == "é"
    with Image.open(path) as im:
        im.load()
        assert im.getpixel((3, 3)) == (255, 0, 0)


@pytest.mark.parametrize("data", [b"", b"\0\0\0\x08ftyp", b"\0\0\0\x18ftypisom" + b"\0" * 12 + b"\0\0\0\x00mdat123", b"not a video at all", recipe.PNG, recipe.PNG + b"\0\0\xff\xffIDAT",
                                  b"\0\0\0\x08ftyp" + b"\0\0\0\x1duuid" + recipe.BOX + b"[1,2"  , b"\0\0\0\x08ftyp" + b"\0\0\0\x1auuid" + recipe.BOX + b"[]"])
def test_a_broken_or_foreign_file_holds_none(tmp_path, data):
    path = tmp_path / "x.mp4"
    path.write_bytes(data)
    assert recipe.read(path) is None
    recipe.write(path, {"family": "h3"})                         # may refuse, never raises


def test_the_settings_come_back_as_they_were():
    tree = {"clarity": {"enabled": True}, "two_stage": {"enabled": False}}
    slots, manifest = _made(tree=tree, sampling={"seed": 77, "steps": 9}, size={"width": 640, "height": 384, "length": 73},
                            **{"module.lora": {"file_1": "style.safetensors", "strength_1": 0.7}})
    r = json.loads(json.dumps(recipe.of(manifest, H3)))
    # another pipeline since: other steps, another feature on, the LoRA gone, everything held back
    other = copy.deepcopy(slots)
    by = {s["id"]: s for s in other}
    by["sampling"]["inputs"].update(seed=1, steps=50)
    by["module.lora"]["inputs"].update(file_1="None", strength_1=1)
    by["settings"]["inputs"]["settings"] = json.dumps({"sharpness": {"enabled": True}, "_off": {"all": True, "modules": ["lora", "few_step"]}, "taste": {"key": "mine"}})
    back, told = recipe.onto(other, r, H3)
    again = stations.plan(stations.apply_inputs(back, {"prompt": {"text": "a red kite"}})[0], H3)
    assert again["queueable"], again["incomplete"]
    assert again["prompt"].pop("taste") == {"key": "mine", "freeze": False}         # the Taste key is the project's, not the video's
    assert again["prompt"] == manifest
    assert told["missing"] == [] and told["project"]["seed"] == 77 and told["project"]["length"] == 73
    assert _tree(back)["_off"] == {"modules": ["few_step"]}


def test_it_goes_to_another_model_and_back():
    _slots, manifest = _made(sampling={"steps": 9})
    back, _told = recipe.onto(stations.slots_for("sd15", H3), recipe.of(manifest, H3), H3)
    assert stations.plan(stations.apply_inputs(back, {"prompt": {"text": "a red kite"}})[0], H3)["prompt"] == manifest
    with pytest.raises(ValueError, match="not offered here"):
        recipe.onto(back, {"family": "nobody"}, H3)


def test_a_file_that_was_renamed_is_found_and_a_missing_one_is_named():
    _slots, manifest = _made(**{"module.lora": {"file_1": "style.safetensors"}})
    r = recipe.of(manifest, H3)
    caps = dict(H3, models=[dict(f, name="renamed.safetensors") if f["kind"] == "lora" else f for f in H3["models"] if f["name"] != "te.safetensors"])
    back, told = recipe.onto(stations.slots_for("h3", caps), r, caps)
    by = {s["id"]: s["inputs"] for s in back}
    assert by["module.lora"]["file_1"] == "renamed.safetensors" and told["missing"] == ["te.safetensors"]
    assert by["model"]["text_encoder"] == "te.safetensors"


def test_values_from_anywhere_do_no_harm():
    r = {"family": "h3", "files": "x", "providers": 3, "sampling": {"steps": "many", "sampler": ["a"], "cfg": float("nan")}, "seed": True, "size": {"width": -4, "height": "9", "length": 1e99, "fps": None},
         "modules": {"lora": {"strength_1": 1e9, "file_1": 5, "../x": 1}, "clarity": {"enabled": "yes"}, "nobody": {}, "two_stage": []}, "prompt": ["x"], "typed": {"text": 4, "timed": 5}, "pictures": {"a": "b"}, "steps": 1}
    fresh = stations.slots_for("h3", H3)
    back, told = recipe.onto(copy.deepcopy(fresh), r, H3)
    assert {s["id"]: s["inputs"] for s in back if s["id"] != "settings"} == {s["id"]: s["inputs"] for s in fresh if s["id"] != "settings"}
    assert told["project"]["prompt"] == "" and told["project"]["seed"] is None and "width" not in told["project"] and told["project"]["typed"] == {}


class _Conn:
    def __init__(self, data):
        self.data, self.sent = data, []

    def capabilities(self): return H3
    def submit(self, manifest): return {"job": {"id": "j1", "state": "queued", "results": {}}}
    def job(self, job_id): return {"id": "j1", "state": "done", "results": {"video": ["a" * 64], "clean": ["b" * 64]}}
    def download(self, sha, dest, should_stop=None): Path(dest).write_bytes(self.data)
    def has(self, sha): return sha == "a" * 64, 0
    def upload(self, path, sha, should_stop=None): self.sent.append(sha)

    def _json(self, method, path, body=None, **_k):
        return {"job_id": "r1"} if method == "POST" else {"state": "done", "result": {"sha": "c" * 64}}


@pytest.mark.parametrize("made, kept", [({"seed": 4, "typed": {"text": "kite"}}, True), ({"seed": 4, "recipe": False}, False), ({"preview": True}, False)])
def test_a_finished_run_signs_its_video_and_a_tool_passes_it_on(tmp_path, monkeypatch, made, kept):
    from core import video_pipe
    monkeypatch.setattr(video_pipe, "comfy_dir", lambda kind: str(tmp_path))
    monkeypatch.setattr(clip_tools.time, "sleep", lambda s: None)
    _slots, manifest = _made()
    conn = _Conn(_clip(tmp_path / "src.mp4").read_bytes())
    r = runs_mod.Runs(tmp_path, lambda: types.SimpleNamespace(conn=conn), lambda e: None)
    r.stop.set()
    try:
        r.submit(manifest, "c1", {"funui_made": dict(made)})
        r._fetch("j1", conn.job("j1"))
        public = r.get("j1")
        assert "typed" not in public["extra"].get("funui_made", {}) and public["outputs"]["video"]
        video, clean = tmp_path / ("a" * 64 + ".mp4"), tmp_path / ("b" * 64 + ".mp4")
        assert (recipe.read(video) is not None) == kept and recipe.read(clean) is None
        got = clip_tools.run_tool(types.SimpleNamespace(session=types.SimpleNamespace(conn=conn)), "interpolate", {"filename": video.name, "type": "temp"}, "", {"factor": 2})
        assert conn.sent == ["a" * 64]                          # the backend is asked for the clip it already has
        new = recipe.read(tmp_path / got["media"]["subfolder"] / got["media"]["filename"])
        assert (new or {}).get("steps") == ([{"tool": "interpolate", "model": "", "options": {"factor": 2}}] if kept else None)
    finally:
        r.close()
