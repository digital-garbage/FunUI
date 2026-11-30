"""The station pipeline and the run follower, with no torch and no backend: capabilities and the backend are fakes."""

import threading
import time

from client import runs as runs_mod
from client import stations

CAPS = {
    "backend_version": "6.0.0",
    "families": {
        "sd15": {"family": "sd15", "title": "Stable Diffusion 1.5", "traits": ["picture_stream", "cfg", "negative_prompt"],
                 "components": ["denoiser"], "outputs": ["picture"],
                 "baseline": {"needs": ["prompt", "size"], "defaults": {"width": 512, "height": 512, "length": 1, "fps": 1,
                                                                        "steps": 20, "cfg": 7.0, "sampler": "euler", "schedule": "normal"}},
                 "modes": {}},
        "h3": {"family": "h3", "title": "MiniMax H3", "traits": ["video_stream", "audio_stream"],
               "components": ["denoiser", "text_encoder", "video_vae", "audio_vae"], "outputs": ["video", "audio"],
               "baseline": {"needs": ["prompt", "size", "length"], "defaults": {"width": 1280, "height": 768, "length": 124, "fps": 24,
                                                                                "steps": 50, "sampler": "euler", "schedule": "simple"}},
               "modes": {}},
    },
    "models": [{"name": "sd15.safetensors", "kind": "checkpoint", "sha256": "a" * 64}],
}


def test_the_model_with_every_file_is_picked_first():
    assert stations.default_family(CAPS) == "sd15"
    with_h3 = dict(CAPS, models=CAPS["models"] + [
        {"name": n, "kind": k, "sha256": c * 64} for n, k, c in
        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))])
    assert stations.default_family(with_h3) == "h3"


def test_stations_make_a_frozen_request():
    slots = stations.slots_for("sd15", CAPS)
    assert [s["id"] for s in slots] == ["model", "prompt", "size", "sampling"]
    slots, refused = stations.apply_inputs(slots, {"prompt": {"text": "an apple"}, "sampling": {"seed": 5, "steps": 4}})
    answer = stations.plan(slots, CAPS)
    assert not refused and answer["queueable"], answer["incomplete"]
    m = answer["prompt"]
    assert m["model"]["files"]["denoiser"]["sha256"] == "a" * 64
    assert m["inputs"]["prompt"] == "an apple" and m["seed"] == 5 and m["sampling"]["steps"] == 4
    assert m["size"] == {"width": 512, "height": 512, "length": 1, "fps": 1}


def test_an_empty_prompt_and_a_missing_file_are_said():
    answer = stations.plan(stations.slots_for("h3", CAPS), CAPS)
    assert not answer["queueable"]
    assert "The prompt is empty." in answer["incomplete"]
    assert any("text encoder file" in r for r in answer["incomplete"])


def test_text_precision_reaches_the_request():
    caps = dict(CAPS, models=CAPS["models"] + [
        {"name": n, "kind": k, "sha256": c * 64} for n, k, c in
        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))])
    slots, _ = stations.apply_inputs(stations.slots_for("h3", caps),
                                     {"prompt": {"text": "x"}, "sampling": {"text_precision": "bf16"}})
    m = stations.plan(slots, caps)["prompt"]
    assert m["model"]["text_precision"] == "bf16" and "cfg" not in m["sampling"]


def test_a_station_form_is_described():
    form = stations.describe(stations.SAMPLING, CAPS, "sd15")
    names = [w["name"] for w in form["widgets"]]
    assert names[:4] == ["seed", "steps", "sampler", "schedule"] and "cfg" in names
    assert stations.describe("SomeComfyNode", CAPS) is None


class FakeConn:
    def __init__(self):
        self.calls = 0
        self.jobs = {}

    def submit(self, manifest):
        self.jobs["j1"] = {"id": "j1", "state": "queued", "progress": {}, "results": {}, "error": None}
        return {"job": dict(self.jobs["j1"])}

    def job(self, jid):
        self.calls += 1
        j = self.jobs[jid]
        if self.calls == 2:
            j.update(state="running", progress={"done": 1, "total": 2})
        elif self.calls >= 3:
            j.update(state="done", results={"picture": ["f" * 64]})
        return dict(j)

    def download(self, sha, dest):
        dest.write_bytes(b"png")
        return dest

    def cancel(self, jid):
        return dict(self.jobs[jid], state="cancelled")


class FakeSession:
    def __init__(self):
        self.conn = FakeConn()


def test_a_run_is_followed_and_its_result_kept_here(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "POLL", 0.02)
    events = []
    session = FakeSession()
    r = runs_mod.Runs(tmp_path, lambda: session, events.append)
    try:
        jid = r.submit({"x": 1}, "c1", {"funui_scene_id": "s"})
        assert r.queue()["pending"][0]["client"] == "c1"
        done = r.wait(jid, 5)
    finally:
        r.close()
    assert done["state"] == "done"
    name = done["outputs"]["images"][0]["filename"]
    assert name == "f" * 64 + ".png" and r.file(name).read_bytes() == b"png"
    assert [e["data"]["state"] for e in events][-1] == "done"
    assert "running" in [e["data"]["state"] for e in events]
    assert r.file("../etc/passwd") is None


def test_no_backend_refuses_a_run(tmp_path):
    r = runs_mod.Runs(tmp_path, lambda: None, lambda e: None)
    try:
        import pytest
        with pytest.raises(RuntimeError, match="No backend"):
            r.submit({}, "c1")
    finally:
        r.close()
