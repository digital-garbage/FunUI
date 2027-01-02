"""The station pipeline and the run follower, with no torch and no backend: capabilities and the backend are fakes."""

import json
import types
from pathlib import Path
import threading
import time

import pytest

from client import runs as runs_mod
from client import catalog, stations

CAPS = {
    "backend_version": "6.0.0",
    "families": {
        "sd15": {"family": "sd15", "title": "Stable Diffusion 1.5", "traits": ["picture_stream", "cfg", "negative_prompt"],
                 "components": ["denoiser"], "outputs": ["picture"],
                 "baseline": {"needs": ["prompt", "size"], "defaults": {"width": 512, "height": 512, "length": 1, "fps": 1,
                                                                        "steps": 20, "cfg": 7.0, "sampler": "euler", "schedule": "normal"}},
                 "modes": {}},
        "h3": {"family": "h3", "title": "MiniMax H3", "traits": ["video_stream", "video_file", "audio_stream"],
               "components": ["denoiser", "text_encoder", "video_vae", "audio_vae"], "outputs": ["video", "audio"],
               "baseline": {"needs": ["prompt", "size", "length"], "defaults": {"width": 1280, "height": 768, "length": 124, "length_grid": [17, 5], "fps": 24,
                                                                                "steps": 50, "sampler": "euler", "schedule": "simple"}},
               "modes": {}, "weights": ["mxfp8", "int8", "int8_fp4", "fp8", "fp8_rot", "fp8_rot_fp4", "fp8_fast"]},
    },
    "models": [{"name": "sd15.safetensors", "kind": "checkpoint", "sha256": "a" * 64}],
    "modules": sorted(catalog.module_decls()),                  # a backend that runs every module this app knows
}


def test_the_model_with_every_file_is_picked_first():
    assert stations.default_family(CAPS) == "sd15"
    with_h3 = dict(CAPS, models=CAPS["models"] + [
        {"name": n, "kind": k, "sha256": c * 64} for n, k, c in
        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))])
    assert stations.default_family(with_h3) == "h3"


def test_stations_make_a_frozen_request():
    slots = stations.slots_for("sd15", CAPS)
    assert [s["id"] for s in slots if not s.get("hidden") and not s["id"].startswith("module.")] == ["model", "prompt", "size", "sampling", "source_image"]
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


def test_a_setting_an_older_backend_does_not_have_stops_the_run_and_is_named():
    import copy
    from client import catalog
    own = catalog.module_decls()["two_stage"]
    there = copy.deepcopy(own)
    values = {"two_stage": {"enabled": True}}
    assert stations._unknown_there(values, {"module_decls": {"two_stage": there}}) == []
    assert stations._unknown_there(values, {}) == []                                    # a backend that does not list them
    there["settings"]["resize"]["options"] = [o for o in there["settings"]["resize"]["options"] if o["value"] != "spectral"]
    got = stations._unknown_there({"two_stage": {**{k: s.get("default") for k, s in own["settings"].items()}, "enabled": True}}, {"module_decls": {"two_stage": there}})
    assert len(got) == 1 and "older code" in got[0] and own["title"] in got[0]
    sharp, old = catalog.module_decls()["sharpness"], copy.deepcopy(catalog.module_decls()["sharpness"])
    del old["settings"]["method"]
    full = {**{k: s.get("default") for k, s in sharp["settings"].items()}, "enabled": True}
    assert stations._unknown_there({"sharpness": full}, {"module_decls": {"sharpness": old}}) == []
    other = next(o["value"] for o in sharp["settings"]["method"]["options"] if o["value"] != full["method"])
    assert "does not have yet" in stations._unknown_there({"sharpness": {**full, "method": other}}, {"module_decls": {"sharpness": old}})[0]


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
        assert r.working()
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


def test_a_run_whose_page_was_closed_goes_to_the_next_page_once(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "POLL", 0.02)
    session = FakeSession()
    r = runs_mod.Runs(tmp_path, lambda: session, lambda event: None)
    try:
        jid = r.submit({"x": 1}, "closed", {"funui_scene_id": "s", "funui_project_id": "p"})
        assert r.left("new", {"closed", "new"}) is None, "its own page is open"
        r.told(jid)                                              # not over yet: this is not its end
        r.wait(jid, 5)
        got = r.left("new", {"new"})
        assert (got["id"], got["client"], got["state"]) == (jid, "new", "done") and got["outputs"]
        assert r.left("third", {"new"}) is None, "the page that took it is open"
        assert r.left("new", {"new"})["id"] == jid, "loaded again before it had the end: it gets it again"
        r.told(jid)
        assert r.left("third", set()) is None, "once"
        others, own = r.submit({"x": 1}, "gone", {"funui_project_id": "p"}), r.submit({"x": 1}, "me", {"funui_project_id": "p"})
        assert r.left("me", {"me"})["id"] == own, "its own before those of others"
        for one in (others, own):
            r.wait(one, 5)
            r.told(one)
        for extra, told in (({}, False), ({"funui_project_id": "p"}, True), ({"funui_project_id": "p", "funui_made": {"preview": True}}, False)):
            jid = r.submit({"x": 1}, "closed", extra)
            r.wait(jid, 5)
            if told:
                r.told(jid)
            assert r.left("new", set()) is None, extra
    finally:
        r.close()


def test_a_failure_that_turns_into_a_result_is_looked_after_again(tmp_path):
    session = FakeSession()
    r = runs_mod.Runs(tmp_path, lambda: session, lambda event: None)
    try:
        jid = r.submit({"x": 1}, "closed", {"funui_project_id": "p"})
        r.wait(jid, 5)
        done = dict(r.jobs[jid]["seen"])
        r._update(jid, {**done, "state": "failed", "results": None, "error": {"reason": "lost"}})
        r.told(jid)
        assert r.left("new", set()) is None
        r._update(jid, done)
        assert r.left("new", set())["id"] == jid
    finally:
        r.close()


def test_a_run_whose_pictures_are_being_sent_counts_as_work(tmp_path, monkeypatch):
    seen = []
    session = FakeSession()
    r = runs_mod.Runs(tmp_path, lambda: session, lambda e: None)
    monkeypatch.setattr(r, "_send_media", lambda conn, manifest: seen.append(r.working()) or (_ for _ in ()).throw(ValueError("gone")))
    try:
        import pytest
        with pytest.raises(ValueError):
            r.submit({"x": 1}, "c1")
        assert seen == [True] and not r.working()
    finally:
        r.close()


def test_no_backend_refuses_a_run(tmp_path):
    r = runs_mod.Runs(tmp_path, lambda: None, lambda e: None)
    try:
        import pytest
        with pytest.raises(RuntimeError, match="No backend"):
            r.submit({}, "c1")
    finally:
        r.close()


def _with_lora():
    from shared.contract import read, validate
    import engine.modules.lora as lora_mod
    decl = validate(read(lora_mod))
    return dict(CAPS, modules=["lora"], module_decls={"lora": decl.to_public()},
                models=CAPS["models"] + [{"name": "style.safetensors", "kind": "lora", "sha256": "e" * 64}])


def test_a_module_gets_a_card_and_joins_only_when_a_file_is_picked():
    caps = _with_lora()
    slots = stations.slots_for("sd15", caps)
    assert next(s for s in slots if s["id"] == "module.lora")["inputs"]["file_1"] == "None"
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "x"}})
    m = stations.plan(slots, caps)["prompt"]
    assert m["plan"] == [] and "lora" not in m["settings"]
    slots, _ = stations.apply_inputs(slots, {"module.lora": {"file_1": "style.safetensors", "strength_1": 0.5}})
    m = stations.plan(slots, caps)["prompt"]
    assert m["plan"] == [{"station": "load", "module": "lora"}]
    assert m["settings"]["lora"]["file_1"] == "e" * 64 and m["settings"]["lora"]["strength_1"] == 0.5


def test_a_module_form_follows_its_settings():
    form = stations.describe(stations.MODULE + "lora", _with_lora(), "sd15")
    by = {w["name"]: w for w in form["widgets"]}
    assert form["title"] == "LoRA" and by["file_1"]["choices"] == ["None", "style.safetensors"]
    assert "shows" not in by["file_2"] and by["strength_1"]["type"] == "FLOAT" and "count" not in by
    assert {by[f"{k}_{n}"]["group"] for k in ("file", "strength", "text_strength", "stage") for n in range(1, 9)} == {f"LoRA {n}" for n in range(1, 9)}


def test_a_lora_a_saved_project_did_not_use_stays_unused():
    caps = _with_lora()
    slots, _ = stations.apply_inputs(stations.slots_for("sd15", caps), {"module.lora": {"file_1": "style.safetensors", "file_3": "style.safetensors"}})
    saved = [dict(s, inputs={**s["inputs"], "count": "2"}) if s["id"] == "module.lora" else s for s in slots]
    now = next(s for s in stations.regroup(saved, caps) if s["id"] == "module.lora")["inputs"]
    assert "count" not in now and "file_3" not in now and now["file_1"] == "style.safetensors"
    assert next(s for s in stations.regroup(slots, caps) if s["id"] == "module.lora")["inputs"]["file_3"] == "style.safetensors", "picked now: all eight count"


def test_a_file_the_backend_lacks_is_said():
    caps = _with_lora()
    slots, _ = stations.apply_inputs(stations.slots_for("sd15", caps),
                                     {"prompt": {"text": "x"}, "module.lora": {"file_1": "gone.safetensors"}})
    answer = stations.plan(slots, caps)
    assert not answer["queueable"] and any("gone.safetensors" in r for r in answer["incomplete"])


def test_mxfp8_is_offered_only_where_the_backend_runs_it():
    files = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]
    plain = dict(CAPS, models=CAPS["models"] + files)
    assert "weights" not in stations.slots_for("h3", plain)[0]["inputs"]
    fast = dict(plain, providers={"weights": ["stored", "mxfp8"]})
    slots, _ = stations.apply_inputs(stations.slots_for("h3", fast), {"prompt": {"text": "x"}, "model": {"weights": "mxfp8"}})
    assert stations.plan(slots, fast)["prompt"]["model"]["weights"] == "mxfp8"
    assert "weights" not in stations.slots_for("sd15", fast)[0]["inputs"]


def test_a_model_offers_the_weight_formats_its_own_loader_declares():
    offered = {"providers": {"weights": ["stored", "int8", "fp8", "fp8_rot"]}}
    declared = lambda *w: {"families": {"newmodel": {"weights": list(w)}}, **offered}
    assert stations.weight_choices("newmodel", declared("int8", "fp8")) == ["stored", "int8", "fp8"]      # any family, not only H3
    assert stations.weight_choices("newmodel", declared()) == ["stored"]
    assert stations.weight_choices("newmodel", {"families": {}, **offered}) == ["stored"]


def test_a_weights_choice_waits_while_the_backend_has_not_yet_said_what_it_offers():
    files = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]
    plain = dict(CAPS, models=CAPS["models"] + files)
    fast = dict(plain, providers={"weights": ["stored", "int8_fp4"]})
    kept = {"model": stations.slots_for("h3", fast)[0]["inputs"] | {"weights": "int8_fp4"}}
    restarting = dict(plain, providers={})
    assert stations.slots_for("h3", restarting, keep=kept)[0]["inputs"].get("weights") == "int8_fp4"
    assert stations.slots_for("h3", fast, keep=kept)[0]["inputs"]["weights"] == "int8_fp4"


def test_attention_and_precision_are_offered_when_the_backend_has_a_choice_and_ride_in_the_providers():
    files = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]
    caps = dict(CAPS, models=CAPS["models"] + files, providers={"attention": ["sdpa", "sage"], "precision": ["bf16", "fp16"]})
    slots = stations.slots_for("h3", caps)
    assert slots[0]["inputs"]["attention"] == "sdpa" and slots[0]["inputs"]["precision"] == "bf16"
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "x"}, "model": {"attention": "sage", "precision": "fp16"}})
    plan = stations.plan(slots, caps)
    assert plan["prompt"]["providers"]["attention"] == "sage" and plan["prompt"]["providers"]["precision"] == "fp16"
    only = dict(caps, providers={"attention": ["sdpa"], "precision": ["bf16"]})
    assert "attention" not in stations.slots_for("h3", only)[0]["inputs"]


def test_the_prompt_enhancer_joins_at_prepare_only_when_switched_on():
    from shared.contract import read, validate
    import engine.modules.prompt_enhancer as pe
    decl = validate(read(pe))
    caps = dict(CAPS, modules=["prompt_enhancer"], module_decls={"prompt_enhancer": decl.to_public()})
    slots = stations.slots_for("sd15", caps)
    assert slots[-1]["id"] == "module.prompt_enhancer"
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a dog"}})
    assert stations.plan(slots, caps)["prompt"]["plan"] == []
    slots, _ = stations.apply_inputs(slots, {"module.prompt_enhancer": {"enabled": True, "engine_model": "google/gemma-3-4b-it"}})
    m = stations.plan(slots, caps)["prompt"]
    assert m["plan"] == [{"station": "prepare", "module": "prompt_enhancer"}]
    assert m["settings"]["prompt_enhancer"]["engine_model"] == "google/gemma-3-4b-it"


def test_a_connected_backend_that_will_not_answer_says_why_not_no_backend():
    from client import web as cw
    class B: session = object(); caps_error = "The server answered 500."
    out = cw._pipeline_answer([], {}, B())
    assert "500" in out["incomplete"][0] and "No backend is connected" not in out["incomplete"][0]
    assert cw._pipeline_answer([], {}, None)["incomplete"] == [cw.NO_BACKEND]


def test_ready_to_generate_asks_the_backend_not_comfyui():
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from client import web as cw

    class Conn:
        base = "http://x"
        def capabilities(self, timeout=None):
            return dict(CAPS, modules_unavailable={"framegen": "nvidia-vfx is not installed", "attention_bandit": "unavailable"})
        def _json(self, method, path, *a, **k):
            return {"gpus": [{"name": "RTX 6000"}], "disk": {"free_gb": 100}}
    class S:
        conn = Conn(); mode = "remote"
        def close(self): pass

    async def go(tmp):
        backend = cw.Backend(tmp / "s", tmp / "i.json", finder=lambda *a, **k: type('F', (), {'session': None, 'how': '', 'tried': []})())
        c = None
        backend.where = "http://x"
        c = TestClient(TestServer(cw.build_app(backend)))
        await c.start_server()
        await asyncio.sleep(0.3)                  # the start-up search ends
        backend.session = S()
        try:
            r = await (await c.get("/fun/api/readiness")).json()
            return r["rows"]
        finally:
            await c.close()
    import tempfile, pathlib
    rows = asyncio.run(go(pathlib.Path(tempfile.mkdtemp())))
    text = " | ".join(r["text"] for r in rows)
    assert "RTX 6000" in text and "framegen" in text and "model files found" in text
    assert "attention_bandit" not in text


def test_old_saved_groups_never_win_over_the_four_groups():
    slots = stations.slots_for("sd15", CAPS)
    old = [dict(s, group="Model" if s["id"] == "model" else "Sampling Old") for s in slots]
    out = stations.regroup(old, CAPS)
    assert [s["group"] for s in out if not s.get("hidden") and not s["id"].startswith("module.")] == ["Loaders", "Preparation", "Preparation", "Sampling", "Preparation"]


def test_a_finished_result_is_fetched_again_after_the_line_comes_back(tmp_path, monkeypatch):
    from client.connection import ServerError
    monkeypatch.setattr(runs_mod, "POLL", 0.02)
    session = FakeSession()
    left = {"n": 3}
    real = session.conn.download

    def flaky(sha, dest):
        if left["n"]:
            left["n"] -= 1
            raise ServerError(0, "The server cannot be reached: Connection refused.")
        return real(sha, dest)
    session.conn.download = flaky
    r = runs_mod.Runs(tmp_path, lambda: session, lambda e: None)
    try:
        jid = r.submit({"x": 1}, "c1", {"funui_scene_id": "s"})
        done = r.wait(jid, 5)
    finally:
        r.close()
    assert done["state"] == "done" and done["outputs"]["images"]


def test_a_reference_goes_into_the_request_and_up_to_the_backend_but_the_aspect_source_stays_here(tmp_path, monkeypatch):
    from core import media
    pic, shape = tmp_path / "ref.png", tmp_path / "shape.png"
    pic.write_bytes(b"not really a picture, only bytes")
    shape.write_bytes(b"the shape picture, other bytes")
    monkeypatch.setattr(media, "path_for", lambda mid: {"m1": pic, "m2": shape}.get(mid))
    caps = {**CAPS, "families": {**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["video_stream", "audio_stream", "start_picture", "references"]}},
            "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]}
    slots = stations.slots_for("h3", caps)
    assert "assets.source_image" in [r["at"] for s in slots for r in s["roles"]]        # the screens still find the aspect source slot
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a lamp"}, "source_image": {"media_id": "m2"}, "reference_1": {"media_id": "m1"}})
    answer = stations.plan(slots, caps)
    media_roles = answer["prompt"]["inputs"]["media"]
    assert list(media_roles) == ["reference_1"] and media_roles["reference_1"][0]["name"] == "ref.png"      # the shape picture is not the first frame
    sha = media_roles["reference_1"][0]["sha256"]

    sent = []

    class Conn:
        def has(self, s):
            return False, 0

        def upload(self, path, s):
            sent.append((str(path), s))
    runs_mod.Runs._send_media(Conn(), answer["prompt"])
    assert sent == [(str(pic), sha)]
    monkeypatch.setitem(stations.MEDIA_FILES, sha, tmp_path / "deleted.png")
    with pytest.raises(ValueError, match="no longer on this computer"):
        runs_mod.Runs._send_media(Conn(), answer["prompt"])


def test_the_video_and_the_audio_vae_get_their_own_files_by_default():
    caps = {**CAPS, "models": [{"name": n, "kind": "vae", "sha256": c * 64} for n, c in (("audio_vae_fp32.safetensors", "a"), ("video_vae_fp16.safetensors", "b"))]}
    assert stations._files_for("video_vae", caps)[0]["name"] == "video_vae_fp16.safetensors"
    assert stations._files_for("audio_vae", caps)[0]["name"] == "audio_vae_fp32.safetensors"


def test_the_enhancer_is_the_station_the_screens_look_for_and_the_module_list_names_it():
    import engine.modules.prompt_enhancer as pe
    from shared.contract import read, validate
    decl = validate(read(pe))
    caps = dict(CAPS, modules=["prompt_enhancer"], module_decls={"prompt_enhancer": decl.to_public()})
    slots = stations.slots_for("sd15", caps)
    enhancer = [s for s in slots if s.get("module") == "prompt_enhancer"][0]
    assert enhancer["node"] == "FunUIEnhancePrompt" and enhancer["id"] == "module.prompt_enhancer"
    form = stations.describe("FunUIEnhancePrompt", caps, "sd15")
    assert {"enabled", "engine_model", "scope", "head", "tail", "to_chat"} <= {w["name"] for w in form["widgets"]}
    listed = stations.ui_manifest(caps, local=("render",))
    ids = [m["id"] for m in listed["modules"]]
    assert "conditioning_prompt_enhancer" in ids and ids[-1] == "render"
    assert {"two_stage", "full_control"} <= {m["id"] for m in stations.ui_manifest({})["modules"]}      # every module is listed with no backend at all


def test_a_check_of_the_stations_alone_does_not_call_the_prompt_empty():
    """The prompt is the scene's and goes in when a run is made: the editor's banner must not say it is missing."""
    slots = stations.slots_for("h3", CAPS)
    alone = stations.plan(slots, CAPS, scene_prompt=True)
    assert "The prompt is empty." not in alone["incomplete"]
    assert "The prompt is empty." in stations.plan(slots, CAPS)["incomplete"]


def _every_module():
    import importlib
    from pathlib import Path
    from shared.contract import read, validate
    decls = {}
    for d in sorted(Path("engine/modules").iterdir()):
        if (d / "__init__.py").exists():
            decl = validate(read(importlib.import_module(f"engine.modules.{d.name}")))
            decls[decl.id] = decl.to_public()
    return dict(CAPS, modules=sorted(decls), module_decls=decls)


def test_the_menus_get_every_features_settings_and_only_stations_get_cards():
    import json
    caps = _every_module()
    man = stations.ui_manifest(caps)
    by = {m["id"]: m for m in man["modules"]}
    assert by["two_stage"]["settings"] and by["two_stage"]["category"] == "sampling"
    assert by["full_control"]["settings"] and man["control"]["full_control"]["controllable"]
    assert all(man["control"][m]["controllable"] for m in ("sla", "compile_model")), "a station feature is found and switched like any other"
    assert man["control"]["two_stage"]["controllable"] and man["sinks"] == [{"node": stations.SETTINGS, "input": "settings"}]
    assert by["lora"]["nodes"] and not by["lora"]["settings"]            # a real station: its own card
    assert not by["full_control"]["nodes"] and not by["two_stage"]["nodes"]
    slots = stations.slots_for("sd15", caps)
    cards = {s["module"] for s in slots if s.get("module")}
    assert "full_control" not in cards and "two_stage" not in cards and "lora" in cards
    assert [s for s in slots if s.get("hidden")][0]["node"] == stations.SETTINGS
    # menu values reach the job
    holder = next(s for s in slots if s.get("hidden"))
    holder["inputs"]["settings"] = json.dumps({"_off": {"modules": ["two_stage"], "all": False}})
    assert "two_stage" in stations.switched_off(stations.tree_of(slots), caps)
    holder["inputs"]["settings"] = json.dumps({"_off": {"all": True}})
    off = stations.switched_off(stations.tree_of(slots), caps)
    assert {"two_stage", "lora", "compile_model"} <= off, "every module, as the screen says"
    holder["inputs"]["settings"] = json.dumps({"_off": {"all": True, "modules": ["lora"], "keep": ["lora"]}})
    off = stations.switched_off(stations.tree_of(slots), caps)
    assert "lora" not in off and "two_stage" in off, "a run that is about one module keeps it on"


def test_the_aspect_source_reshapes_the_size_by_the_chosen_basis(monkeypatch):
    from core import media
    assert stations.shape_to(1024, 1024, 16 / 9, "short") == (1824, 1024)
    assert stations.shape_to(1024, 1024, 16 / 9, "long") == (1024, 576)
    assert stations.shape_to(1024, 1024, 16 / 9, "area") == (1376, 768)
    assert stations.shape_to(1024, 1024, 9 / 16, "short") == (1024, 1824)
    monkeypatch.setattr(media, "get", lambda mid: {"width": 1920, "height": 1080} if mid == "m1" else None)
    slots = stations.slots_for("sd15", CAPS)
    assert any(r["at"] == "project.resolution_basis" for s in slots for r in s["roles"])      # the project settings show the switch
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a"}, "size": {"width": 1024, "height": 1024, "resolution_basis": "long"}})
    assert stations.plan(slots, CAPS)["prompt"]["size"]["width"] == 1024 and stations.plan(slots, CAPS)["prompt"]["size"]["height"] == 1024     # no picture: as typed
    caps = dict(CAPS, families={**CAPS["families"], "sd15": {**CAPS["families"]["sd15"], "traits": CAPS["families"]["sd15"]["traits"] + ["start_picture"]}})
    slots = stations.slots_for("sd15", caps)
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a"}, "size": {"width": 1024, "height": 1024, "resolution_basis": "long"}, "source_image": {"media_id": "m1"}})
    assert stations.plan(slots, caps)["prompt"]["size"] == {"width": 1024, "height": 576, "length": 1, "fps": 1}


def test_a_screens_extra_enhancer_inputs_do_not_rebuild_the_pipeline_and_pictures_survive_a_rebuild():
    caps = _every_module()
    caps = dict(caps, families={**caps["families"], "sd15": {**caps["families"]["sd15"], "traits": caps["families"]["sd15"]["traits"] + ["references", "start_picture"]}})
    slots = stations.slots_for("sd15", caps)
    for s in slots:
        if s["id"] == "module.prompt_enhancer":
            s["inputs"] = {**s["inputs"], "image": "m1", "use_image": True}           # what the screen adds from the first reference
    fresh = stations.slots_for("sd15", caps, {s["id"]: s.get("inputs") or {} for s in slots})
    assert not stations.needs_rebuild(fresh, slots)
    picked = [dict(s, inputs={**s["inputs"], "prepare": "{}", "full": True}) if s["id"] == "reference_1" else s for s in slots]
    assert picked != slots and not stations.needs_rebuild(fresh, picked), "a video picked for one run brings how it is prepared"
    other = stations.slots_for("sd15", dict(caps, models=caps["models"]))
    assert stations.needs_rebuild([s for s in other if s["id"] != "size"], slots)
    slots, _ = stations.apply_inputs(slots, {"reference_1": {"media_id": "m7"}, "source_image": {"media_id": "m8"}})
    again = stations.slots_for("sd15", caps, {s["id"]: s.get("inputs") or {} for s in slots})
    got = {s["id"]: s["inputs"].get("media_id") for s in again if s["id"] in ("reference_1", "source_image")}
    assert got == {"reference_1": "m7", "source_image": "m8"}


def test_a_feature_switched_on_here_but_missing_on_the_backend_stops_the_run_and_is_named():
    import json
    others = [m for m in sorted(catalog.module_decls()) if m != "two_stage"]
    h3 = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]
    fams = {**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["video_stream", "audio_stream", "stages"]}}
    base = dict(CAPS, families=fams, modules=others, models=CAPS["models"] + h3)
    for caps, words in ((base, "update the backend"), (dict(base, modules_unavailable={"two_stage": "nvidia-vfx is not installed"}), "nvidia-vfx is not installed")):
        slots = stations.slots_for("h3", caps)
        holder = next(s for s in slots if s.get("hidden"))
        holder["inputs"]["settings"] = json.dumps({"two_stage": {"enabled": True}})
        slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a"}})
        answer = stations.plan(slots, caps)
        assert not answer["queueable"]
        text = " ".join(answer["incomplete"])
        assert "Two stages" in text and words in text, text
        next(x for x in slots if x.get("hidden"))["inputs"]["settings"] = json.dumps({"two_stage": {"enabled": False}})
        assert stations.plan(slots, caps)["queueable"]                  # switched off: nothing is missing


@pytest.mark.parametrize("modifiers_visible", [False, True])
def test_sla_with_saved_attention_modifiers(monkeypatch, modifiers_visible):
    hidden = stations.HIDDEN_MODIFIERS
    if modifiers_visible:
        monkeypatch.setattr(stations, "HIDDEN_MODIFIERS", frozenset())
    h3 = [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]
    fams = {**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["video_stream", "audio_stream", "stages", "shot_prompts", "block_rows", "negative_prompt", "references"]}}
    caps = dict(CAPS, families=fams, models=CAPS["models"] + h3)
    slots = stations.slots_for("h3", caps)
    attention = [m for m, d in catalog.module_decls().items() if "attention" in d["hooks"] and m != "sla"]
    tree = {m: {"enabled": True} for m in attention if "enabled" in catalog.module_decls()[m]["settings"]}
    tree["reins"] = {"enabled": True, "strength": 0.02}
    next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps(tree)
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a", "negative": "blur"}, "module.sla": {"enabled": True}})
    answer = stations.plan(slots, caps)
    assert answer["queueable"], answer["incomplete"]
    order = [p["module"] for p in answer["prompt"]["plan"]]
    assert "sla" in order
    if modifiers_visible:
        # SLA answers attention itself, so modifiers must run before it.
        assert "attention_bandit" in order
        assert all(order.index(m) < order.index("sla") for m in attention if m in order), order
    else:
        assert hidden.isdisjoint(order)
        assert stations.tree_of(answer["slots"]) == tree
        assert next(s for s in slots if s["id"] == "prompt")["inputs"]["negative"] == "blur"
        assert answer["prompt"]["inputs"]["negative"] == "blur", "Shadow negative reads it, so it goes to the backend"
        manifest = stations.ui_manifest(caps)
        visible = {m["id"] for m in manifest["modules"]}
        assert hidden.isdisjoint(visible)
        assert hidden.isdisjoint(manifest["control"])
        assert hidden <= set(manifest["installed"])
        assert {"sla", "codec_pruning", "few_step", "conditioning_prompt_enhancer", "conditioning_shot_camera"} <= visible
        assert any(r["at"] == "project.negative" for s in slots for r in s.get("roles", []))
        sd15 = stations.slots_for("sd15", caps)
        assert any(r["at"] == "project.negative" for s in sd15 for r in s.get("roles", []))


def test_a_file_the_backend_knows_belongs_to_another_model_is_not_this_models():
    files = [{"name": "a.safetensors", "kind": "checkpoint", "sha256": "1" * 64, "fits": ["sd15:denoiser"]},
             {"name": "video.safetensors", "kind": "denoiser", "sha256": "2" * 64, "fits": ["h3:denoiser"]},
             {"name": "te.safetensors", "kind": "text_encoder", "sha256": "3" * 64, "fits": ["h3:text_encoder", "h3_image:text_encoder"]},
             {"name": "vv.safetensors", "kind": "vae", "sha256": "4" * 64, "fits": ["h3:video_vae", "h3_image:video_vae"]},
             {"name": "old.safetensors", "kind": "vae", "sha256": "5" * 64}]                      # an older backend says nothing: by kind, as before
    fams = {**CAPS["families"], "h3_image": {"family": "h3_image", "title": "MiniMax H3-Image", "traits": ["picture_stream"], "components": ["denoiser", "text_encoder", "video_vae"],
                                             "outputs": ["picture"], "baseline": {"needs": ["prompt", "size"], "defaults": {"width": 1024, "height": 1024, "length": 1, "fps": 1, "steps": 6, "sampler": "euler", "schedule": "simple"}}, "modes": {}}}
    caps = dict(CAPS, families=fams, models=files)
    by = stations.families(caps)
    assert stations._ready(by["sd15"], caps)
    assert not stations._ready(by["h3_image"], caps)                         # the video denoiser is not an image denoiser
    assert stations._ready(by["h3"], dict(caps, models=files + [{"name": "av.safetensors", "kind": "vae", "sha256": "6" * 64, "fits": ["h3:audio_vae"]}]))


def test_a_first_and_a_last_frame_reach_the_model_as_its_start_and_end_pictures(tmp_path, monkeypatch):
    from core import media
    first, last = tmp_path / "first.png", tmp_path / "last.png"
    first.write_bytes(b"first picture bytes")
    last.write_bytes(b"last picture bytes")
    monkeypatch.setattr(media, "path_for", lambda mid: {"f": first, "l": last}.get(mid))
    caps = {**CAPS, "families": {**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["video_stream", "audio_stream", "start_picture", "references"]}},
            "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]}
    slots = stations.slots_for("h3", caps)
    roles = [r["at"] for s in slots for r in s["roles"]]
    assert "assets.first_frame" in roles and "assets.last_frame" in roles and "assets.source_image" in roles
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a lamp"}, "first_frame": {"media_id": "f"}, "last_frame": {"media_id": "l"}})
    media_roles = stations.plan(slots, caps)["prompt"]["inputs"]["media"]
    assert media_roles["source_image"][0]["name"] == "first.png" and media_roles["last_image"][0]["name"] == "last.png"
    last.unlink()
    answer = stations.plan(slots, caps)
    assert not answer["queueable"] and any("Last frame" in r and "no longer on this computer" in r for r in answer["incomplete"])
    plain = stations.slots_for("sd15", CAPS)                         # a model with no start picture has neither slot, and still takes its shape from a picture
    assert [s["id"] for s in plain if s["id"] in ("first_frame", "last_frame", "source_image")] == ["source_image"]
    edits = {**caps, "families": {**caps["families"], "h3": {**caps["families"]["h3"], "traits": ["start_picture", "references"]}}}
    still = stations.slots_for("h3", edits)                          # a picture has no end: only the picture to start from
    assert [s["id"] for s in still if s["id"] in ("first_frame", "last_frame")] == ["first_frame"]


def test_guide_frames_reach_the_job_with_their_time_and_strength_in_the_clips_shape(tmp_path, monkeypatch):
    from PIL import Image

    from core import media
    paths = {}
    for name in ("g", "l"):
        Image.new("RGB", (200, 100), (200, 10, 10)).save(tmp_path / f"{name}.png")
        paths[name] = tmp_path / f"{name}.png"
    monkeypatch.setattr(media, "path_for", paths.get)
    caps = {**CAPS, "families": {**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["start_picture", "guide_frames"]}},
            "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]}
    slots = stations.slots_for("h3", caps)
    assert {"last_frame", "guide_1", "guide_8"} <= {s["id"] for s in slots}
    slots, refused = stations.apply_inputs(slots, {"size": {"width": 256, "height": 256}, "last_frame": {"media_id": "l"},
                                                   "guide_2": {"media_id": "g", "at": 1.5, "strength": 0.4}})
    assert not refused
    answer = stations.plan(slots, caps)                              # no text: the pictures say what to make
    sent = answer["prompt"]["inputs"]["media"]
    assert {role: [{k: v for k, v in m.items() if k != "sha256"} for m in items] for role, items in sent.items()} \
        == {"guide_2": [{"name": "g.png", "at": 1.5, "strength": 0.4}], "last_image": [{"name": "l.png"}]}
    with Image.open(stations.MEDIA_FILES[sent["guide_2"][0]["sha256"]]) as shaped:
        assert shaped.size == (256, 256)
    paths["g"].unlink()
    assert any("Guide frame" in r and "no longer on this computer" in r for r in stations.plan(slots, caps)["incomplete"])


def test_a_picture_shapes_the_size_of_every_model(monkeypatch):
    from core import media
    monkeypatch.setattr(media, "get", lambda mid: {"width": 200, "height": 100} if mid == "w" else None)
    slots = stations.slots_for("sd15", CAPS)
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a lamp"}, "size": {"width": 512, "height": 512}, "source_image": {"media_id": "w"}})
    sent = stations.plan(slots, CAPS)["prompt"]
    assert 1.9 < sent["size"]["width"] / sent["size"]["height"] < 2.1 and not (sent["inputs"].get("media") or {}).get("source_image")


def test_the_stage_of_a_lora_counts_only_while_two_stages_runs():
    caps = _every_module()
    decls = stations.modules(caps)
    lora = next(d for d in stations.describe(stations.MODULE + "lora", caps)["widgets"] if d["name"] == "stage_1")
    assert lora["needs_module"] == ["two_stage"]
    settings = lambda on: {"lora": {"stage_1": "Second", "strength_1": 0.5}, "two_stage": {"enabled": on}}
    for values, off, want in ((settings(True), set(), "Second"), (settings(False), set(), "Both"), (settings(True), {"two_stage"}, "Both"), ({"lora": {"stage_1": "Second", "strength_1": 0.5}}, set(), "Both")):
        stations._only_with(values, decls, off)
        assert values["lora"] == {"stage_1": want, "strength_1": 0.5}
    for family, want in (("h3", "Second"), ("h3_image", "Both"), ("sd15", "Both")):              # switched on in the project, but this model has no stages
        values = settings(True)
        stations._only_with(values, decls, set(), stations.families({"families": catalog.family_decls()})[family].traits)
        assert values["lora"]["stage_1"] == want, family


def test_a_veda_file_that_is_gone_does_not_stop_a_run_that_does_not_use_veda():
    caps = _every_module()
    slot = {"id": "module.sla", "module": "sla", "inputs": {"enabled": True, "method": "sla", "veda_predictor": "gone.safetensors"}}
    values, problems = stations.module_settings([slot], caps)
    assert problems == [] and values["sla"]["veda_predictor"] == ""
    slot["inputs"]["method"] = "veda"
    _values, problems = stations.module_settings([slot], caps)
    assert any("gone.safetensors" in p for p in problems)             # Veda picked: the missing file is said
    slots = [{"id": "settings", "node": stations.SETTINGS, "inputs": {"settings": {"sla": {"enabled": True, "method": "sla", "veda_predictor": "gone.safetensors"}}}}]
    values, problems = stations.module_settings(slots, caps)
    assert problems == []


def test_the_last_capabilities_answer_is_served_while_a_slow_backend_is_asked_again():
    import types
    from client import web
    calls = []

    class Conn:
        def capabilities(self, timeout=None):
            calls.append(1)
            if len(calls) > 1:
                raise OSError("busy")
            return {"modules": ["sla"]}
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=Conn()), caps_error="")
    assert web._caps(backend) == {"modules": ["sla"]}
    backend.caps_kept = (backend.session, backend.caps_kept[1], 0.0)          # the answer is old now
    assert web._caps(backend) == {"modules": ["sla"]}                          # served at once, whatever the backend says next
    for _ in range(100):
        if len(calls) > 1 and not getattr(backend, "caps_refreshing", False):
            break
        time.sleep(0.02)
    assert web._caps(backend) == {"modules": ["sla"]}                          # a failed look does not lose it


def test_a_menu_that_opens_asks_the_backend_for_its_files_now():
    import types
    from client import web
    state = {"files": ["a"]}

    class Conn:
        def capabilities(self, timeout=None):
            return {"models": list(state["files"])}
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=Conn()), caps_error="")
    assert web._caps(backend) == {"models": ["a"]}
    state["files"] = ["a", "adapter"]
    backend.caps_kept = (backend.session, backend.caps_kept[1], 0.0)          # old answer
    assert web._caps(backend, fresh=True) == {"models": ["a", "adapter"]}      # waited for, not served stale


def test_files_the_backend_wrote_itself_are_asked_for_before_the_next_run():
    import types
    from client import web
    files, failing = ["a"], [False]

    class Conn:
        def capabilities(self, timeout=None):
            if failing[0]:
                raise OSError("busy")
            return {"models": list(files)}
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=Conn()), caps_error="")
    web._caps(backend)
    files.append("preview")
    backend.caps_changed, failing[0] = True, True
    assert web._caps(backend) == {"models": ["a"]} and backend.caps_changed          # it could not say yet: asked again next time
    failing[0] = False
    assert web._caps(backend) == {"models": ["a", "preview"]} and not backend.caps_changed


def test_another_model_takes_its_own_files_not_the_ones_picked_for_the_last(monkeypatch):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from client import web as cw
    from client.web import Backend, build_app
    import tempfile
    from pathlib import Path
    files = (("dit", "denoiser", "b"), ("other_dit", "denoiser", "1"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))
    caps = {**CAPS, "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in files]}
    state = Path(tempfile.mkdtemp())
    backend = Backend(state, state / "install", finder=lambda *a, **k: None)
    monkeypatch.setattr(cw, "_editor_caps", lambda b: caps)
    model = lambda answer: next(s["inputs"] for s in answer["slots"] if s["id"] == "model")  # noqa: E731

    async def go():
        async with TestClient(TestServer(build_app(backend))) as client:
            async def post(slots, **inputs):
                return await (await client.post("/fun/api/pipeline", json={"slots": slots, "inputs": {"model": inputs} if inputs else {}})).json()
            h3 = await post(stations.slots_for("h3", caps), denoiser="other_dit")
            assert model(h3)["denoiser"] == "other_dit"
            sd = await post(h3["slots"], family="sd15")
            back = await post(sd["slots"], family="h3")
            mixed = [dict(s, inputs={**s["inputs"], "denoiser": model(sd)["denoiser"]}) if s["id"] == "model" else s for s in back["slots"]]
            gone = [dict(s, inputs={**s["inputs"], "denoiser": "deleted.safetensors"}) if s["id"] == "model" else s for s in back["slots"]]
            return sd, back, stations.slots_for("h3", caps, {s["id"]: s["inputs"] for s in mixed}), await post(gone)
    sd, back, mended, gone = asyncio.run(go())
    assert model(sd)["denoiser"] in [m["name"] for m in caps["models"] if m["kind"] == "checkpoint"]
    assert model(back)["denoiser"] == "other_dit" and not any("none is picked" in r for r in back["incomplete"])
    assert model({"slots": mended})["denoiser"] == "dit", "a file another model left behind"
    assert model(gone)["denoiser"] == "deleted.safetensors", "a file that is gone stays named"


def test_each_model_keeps_its_own_settings_across_a_switch(monkeypatch):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from client import web as cw
    from client.web import Backend, build_app
    import tempfile
    from pathlib import Path
    decls = catalog.family_decls()
    files = (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"), ("proj", "text_encoder", "f"))
    caps = {**CAPS, "families": {**CAPS["families"], "h3": decls["h3"], "ltx": decls["ltx"]},
            "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in files]}
    state = Path(tempfile.mkdtemp())
    backend = Backend(state, state / "install", finder=lambda *a, **k: None)
    monkeypatch.setattr(cw, "_editor_caps", lambda b: caps)
    of = lambda answer, slot: next((s["inputs"] for s in answer["slots"] if s["id"] == slot), None)  # noqa: E731
    mine = {"module.sla": {"enabled": True}, "module.compile_model": {"enabled": True}, "sampling": {"steps": 31, "seed": 1, "schedule": "h3_refine"}}

    async def go():
        async with TestClient(TestServer(build_app(backend))) as client:
            async def post(slots, inputs):
                return await (await client.post("/fun/api/pipeline", json={"slots": slots, "inputs": inputs})).json()
            h3 = await post(stations.slots_for("h3", caps), mine)
            ltx = await post(h3["slots"], {"model": {"family": "ltx"}})
            ltx2 = await post(ltx["slots"], {"sampling": {"steps": 9, "seed": 2}})
            back = await post(ltx2["slots"], {"model": {"family": "h3"}})
            again = await post(back["slots"], {"model": {"family": "ltx"}})
            broken = [dict(s, by_family={"ltx": "x", "sd15": {"model": 3}}) if s["id"] == "model" else s for s in back["slots"]]
            return ltx, back, again, await post(broken, {"model": {"family": "ltx"}})
    ltx, back, again, broken = asyncio.run(go())
    assert of(ltx, "module.sla") is None and of(ltx, "module.compile_model") is None
    assert of(back, "module.sla")["enabled"] is True and of(back, "module.compile_model")["enabled"] is True
    assert of(back, "sampling")["steps"] == 31 and of(back, "sampling")["seed"] == 2, "steps are the model's, the seed is the project's"
    assert of(back, "sampling")["schedule"] == "h3_refine" and of(ltx, "sampling")["schedule"] == "ltx_distilled"
    assert of(again, "sampling")["steps"] == 9
    assert of(broken, "model")["family"] == "ltx"


def test_a_taste_key_refusal_says_the_whole_rule():
    from client import taste
    caps = _every_module()
    for bad in ("x" * 90, "_abc"):
        slots = stations.slots_for("sd15", caps)
        slots, _ = stations.apply_inputs(slots, {"settings": {"settings": json.dumps({"taste": {"key": bad}})}, "prompt": {"text": "a lamp"}})
        assert any("at most 64 characters" in r and "starts with a letter" in r for r in stations.plan(slots, caps)["incomplete"])
        with pytest.raises(ValueError, match="at most 64 characters"):
            taste._dir(bad)


def test_with_no_backend_the_editor_still_builds_the_stations_and_keeps_every_setting_it_is_given():
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from client import web as cw
    from client.web import Backend, build_app
    import tempfile
    from pathlib import Path
    state = Path(tempfile.mkdtemp())
    backend = Backend(state, state / "install", finder=lambda *a, **k: None)
    view = cw._editor_caps(backend)
    assert view["live"] is False and "h3" in view["families"] and view["models"] == []         # the models are known from this app's own declarations

    async def go():
        async with TestClient(TestServer(build_app(backend))) as client:
            got = await (await client.get("/fun/api/pipeline")).json()
            assert got["slots"] and got["queueable"] is False and got["incomplete"] == [cw.NO_BACKEND]
            tree = {"sla": {"enabled": True, "method": "veda", "veda_predictor": "gone.safetensors"}, "two_stage": {"enabled": True}}
            old = [dict(x, roles=[]) if x["id"] == "size" else x for x in got["slots"]]          # saved by an earlier version
            again = await (await client.post("/fun/api/pipeline", json={"slots": old})).json()
            assert [x["roles"] for x in again["slots"]] == [x["roles"] for x in got["slots"]]
            foreign = await (await client.post("/fun/api/pipeline", json={"slots": [{"id": "model", "node": "SomeLoader", "inputs": {}}]})).json()
            assert foreign["slots"] == got["slots"], "nodes that are not this app's stations: the standard pipeline"
            posted = await (await client.post("/fun/api/pipeline", json={"slots": got["slots"], "inputs": {"settings": {"settings": json.dumps(tree)}}})).json()
            return got, posted
    got, posted = asyncio.run(go())
    kept = next(s for s in posted["slots"] if s["id"] == "settings")["inputs"]["settings"]
    assert json.loads(kept)["sla"]["method"] == "veda"                                             # a plain edit saved with nobody to ask
    assert posted["queueable"] is False and posted["incomplete"] == [cw.NO_BACKEND]


def test_a_growing_video_is_copied_over_itself_and_dropped_when_the_run_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "POLL", 0.02)
    events = []
    versions = [(1, "a" * 64, 20, b"v1"), (2, "b" * 64, 40, b"v2")]

    class Conn(FakeConn):
        def job(self, jid):
            self.calls += 1
            j = self.jobs[jid]
            if 2 <= self.calls <= 40:
                n, sha, frames, _ = versions[0 if self.calls < 15 else 1]
                j.update(state="running", progress={"done": 1, "total": 2}, partial={"kind": "video", "sha": sha, "frames": frames, "total": 100, "n": n})
            elif self.calls > 40:
                j.update(state="done", partial=None, results={"video": ["c" * 64]})
            return dict(j)

        def download(self, sha, dest):
            dest.write_bytes({v[1]: v[3] for v in versions}.get(sha, b"final"))
            return dest

    session = FakeSession()
    session.conn = Conn()
    r = runs_mod.Runs(tmp_path, lambda: session, events.append)
    try:
        jid = r.submit({"x": 1}, "c1")
        done = r.wait(jid, 10)
    finally:
        r.close()
    lives = [e["data"]["live"] for e in events if e["data"].get("live")]
    assert [l["n"] for l in lives][0] == 1 and lives[-1]["n"] == 2 and lives[-1]["frames"] == 40
    assert lives[-1]["filename"] == f"{jid}-live-2.mp4"
    assert done["state"] == "done" and done["live"] is None
    assert r.file(f"{jid}-live-2.mp4") is None              # the finished clip replaces it
    assert r.file("c" * 64 + ".mp4").read_bytes() == b"final"


def test_the_app_knows_the_backend_is_busy_while_a_run_or_its_result_is_on_the_way(tmp_path):
    r = runs_mod.Runs(tmp_path, lambda: None, lambda e: None)
    assert not r.working()
    r.jobs["a"] = {"seen": {"state": "running"}, "outputs": None}
    assert r.working()
    r.jobs["a"] = {"seen": {"state": "done"}, "outputs": None}
    assert r.working(), "a finished run whose result has not come back yet"
    r.jobs["a"] = {"seen": {"state": "done"}, "outputs": {"video": []}}
    assert not r.working()


def test_the_growing_video_is_joined_here_from_the_parts_the_backend_sends(tmp_path, monkeypatch):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        import pytest
        pytest.skip("no ffmpeg")
    parts = {}
    for k in range(2):
        out = tmp_path / f"src{k}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=0.5",
                        "-f", "lavfi", "-i", "sine=duration=0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], check=True)
        parts[chr(97 + k) * 64] = out.read_bytes()

    class Conn:
        got = []

        def download(self, sha, dest):
            Conn.got.append(sha)
            dest.write_bytes(parts[sha])
            return dest

    session = types.SimpleNamespace(conn=Conn())
    cache = tmp_path / "cache"
    r = runs_mod.Runs(cache, lambda: session, lambda e: None)
    try:
        r.jobs["j"] = {"seen": {}, "outputs": None, "extra": {}, "client": ""}
        assert r._fetch_live("j", {"kind": "video", "parts": ["a" * 64], "frames": 12, "total": 24, "n": 1})
        assert r._fetch_live("j", {"kind": "video", "parts": ["a" * 64, "b" * 64], "frames": 24, "total": 24, "n": 2})
        assert Conn.got == ["a" * 64, "b" * 64], "each part is fetched once"
        count = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0",
                                str(cache / "j-live-2.mp4")], capture_output=True, text=True).stdout.strip()
        assert count == "24"
    finally:
        r.close()


def test_a_finished_streamed_run_is_joined_here_from_its_parts(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        import pytest
        pytest.skip("no ffmpeg")
    parts = {}
    for k in range(3):
        out = tmp_path / f"src{k}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=0.5", "-f", "lavfi", "-i", "sine=duration=0.5",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], check=True)
        parts[chr(97 + k) * 64] = out.read_bytes()

    class Conn:
        def download(self, sha, dest):
            dest.write_bytes(parts[sha])
            return dest

    session = types.SimpleNamespace(conn=Conn())
    cache = tmp_path / "cache"
    r = runs_mod.Runs(cache, lambda: session, lambda e: None)
    try:
        r.jobs["j"] = {"seen": {}, "outputs": None, "extra": {}, "client": ""}
        r._fetch("j", {"state": "done", "results": {"video_parts": list(parts)}})
        got = r.jobs["j"]["outputs"]
        assert got["video"] == [{"filename": "j-whole.mp4", "subfolder": "", "type": "temp", "kind": "video"}]
        count = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0",
                                str(cache / "j-whole.mp4")], capture_output=True, text=True).stdout.strip()
        assert count == "36" and not list(cache.glob("j-part*"))
    finally:
        r.close()


def test_a_download_cut_short_asks_again_and_keeps_what_it_has(tmp_path, monkeypatch):
    import hashlib
    from client import connection
    monkeypatch.setattr(connection.time, "sleep", lambda _s: None)
    data = b"abcdefgh" * 1000
    sha = hashlib.sha256(data).hexdigest()
    conn = connection.Connection("http://x")
    conn.chunk = 3000
    calls = []

    def fake(method, path, body=None, headers=None, timeout=0):
        calls.append(headers["Range"])
        if len(calls) in (2, 3):
            raise connection.ServerError(0, "The connection broke during the answer (IncompleteRead).")
        start, end = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        piece = data[start:end + 1]
        return 206, {"Content-Range": f"bytes {start}-{start + len(piece) - 1}/{len(data)}"}, piece
    monkeypatch.setattr(conn, "_request", fake)
    out = conn.download(sha, tmp_path / "out.bin")
    assert out.read_bytes() == data and calls[0] == "bytes=0-2999" and len(calls) == 1 + 4 + 2   # four pieces at once; the two broken asks were asked again


def test_a_download_comes_over_several_requests_at_once_and_a_lost_piece_resumes_without_a_gap(tmp_path, monkeypatch):
    import hashlib
    import threading
    from client import connection
    monkeypatch.setattr(connection.time, "sleep", lambda _s: None)
    data = bytes(range(256)) * 400
    sha = hashlib.sha256(data).hexdigest()
    conn = connection.Connection("http://x")
    conn.chunk = 10_000
    live, peak, lock, broken = [0], [0], threading.Lock(), {"on": True}

    def fake(method, path, body=None, headers=None, timeout=0):
        a, b = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        try:
            threading.Event().wait(0.01)
            if broken["on"] and a >= 60_000:
                raise connection.ServerError(500, "gone")
            piece = data[a:b + 1]
            return 206, {"Content-Range": f"bytes {a}-{a + len(piece) - 1}/{len(data)}"}, piece
        finally:
            with lock:
                live[0] -= 1
    monkeypatch.setattr(conn, "_request", fake)
    import pytest
    with pytest.raises(connection.ServerError):
        conn.download(sha, tmp_path / "out.bin")
    part = tmp_path / f".{sha[:16]}.part"
    assert part.read_bytes() == data[:part.stat().st_size] and part.stat().st_size <= 60_000     # no gap kept
    broken["on"] = False
    out = conn.download(sha, tmp_path / "out.bin")
    assert out.read_bytes() == data and peak[0] > 1 and conn.last_download["bytes"] == len(data)


def test_a_surprise_in_bringing_a_result_back_does_not_stop_the_follower(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_mod, "POLL", 0.02)
    session = FakeSession()
    real, tries = session.conn.download, []

    def odd(sha, tmp):
        tries.append(1)
        if len(tries) == 1:
            raise KeyError("not what the code expected")
        return real(sha, tmp)

    session.conn.download = odd
    r = runs_mod.Runs(tmp_path, lambda: session, lambda e: None)
    try:
        done = r.wait(r.submit({"x": 1}, "c1"), 5)
    finally:
        r.close()
    assert done["state"] == "done" and done["outputs"]["images"]


def test_the_taste_key_is_a_setting_of_the_local_taste_module_so_a_saved_key_is_kept_and_shown():
    listed = stations.ui_manifest({}, local=("taste", "render"))["modules"]
    taste = next(m for m in listed if m["id"] == "taste")
    assert set(taste["settings"]) == {"key", "freeze"} and taste["category"] == "system"
    assert next(m for m in listed if m["id"] == "render")["settings"] == {}


def test_a_taste_key_set_in_engine_settings_is_the_key_the_run_teaches():
    import json
    slots = [{"id": "settings", "node": stations.SETTINGS, "inputs": {"settings": json.dumps({"taste": {"key": "default", "freeze": True}})}},
             {"id": "taste", "node": stations.TASTE, "inputs": {"key": "", "freeze": False}}]
    assert stations.taste_of(slots) == {"key": "default", "freeze": True}
    slots[1]["inputs"]["key"] = "style"
    assert stations.taste_of(slots)["key"] == "style", "the Sampler's own field still wins when it is filled"
    assert stations.taste_of([slots[1]]) == {"key": "style", "freeze": False}


def test_big_learned_goes_once_by_content():
    import hashlib
    import json
    from client import runs as runs_mod

    class Conn:
        def __init__(self):
            self.held, self.sent = set(), 0

        def has(self, sha):
            return sha in self.held, 0

        def upload(self, path, sha):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            self.held.add(sha)
            self.sent += 1

    conn = Conn()
    bank = {"neg": ["x" * (runs_mod.BIG_LEARNED + 1)], "pos": []}
    made = []
    for _ in range(2):
        manifest = {"learned": {"echoshift": {"bank": json.loads(json.dumps(bank))}, "small": {"v": [1]}}}
        runs_mod.Runs._send_learned(conn, manifest)
        made.append(manifest)
    assert conn.sent == 1
    assert made[0]["learned"]["echoshift"]["bank"] == made[1]["learned"]["echoshift"]["bank"]
    assert set(made[0]["learned"]["echoshift"]["bank"]) == {"asset"}
    assert made[0]["learned"]["small"] == {"v": [1]}


def test_the_live_stats_chip_is_answered_by_the_connected_backend():
    import asyncio
    import pathlib
    import tempfile
    from aiohttp.test_utils import TestClient, TestServer
    from client import web as cw

    class Conn:
        base = "http://x"
        def _json(self, method, path, *a, **k):
            assert (method, path) == ("GET", "/api/stats")
            return {"cpu": 12.0, "ram": {"used_gb": 3, "total_gb": 40}}
    class S:
        conn = Conn(); mode = "remote"
        def close(self): pass

    async def go(tmp):
        backend = cw.Backend(tmp / "s", tmp / "i.json", finder=lambda *a, **k: type('F', (), {'session': None, 'how': '', 'tried': []})())
        c = TestClient(TestServer(cw.build_app(backend)))
        await c.start_server()
        await asyncio.sleep(0.3)
        try:
            none = await c.get("/fun/api/stats")
            backend.session = S()
            got = await (await c.get("/fun/api/stats")).json()
            return none.status, got
        finally:
            await c.close()
    status, got = asyncio.run(go(pathlib.Path(tempfile.mkdtemp())))
    assert status == 409 and got["cpu"] == 12.0


def test_shot_camera_lives_in_the_engine_menu_not_as_a_station():
    from shared.contract import read, validate
    import engine.modules.shot_camera as sc
    decl = validate(read(sc))
    caps = dict(CAPS, modules=["shot_camera"], module_decls={"shot_camera": decl.to_public()})
    assert not stations.is_station(decl)
    assert not [s for s in stations.slots_for("sd15", caps) if s.get("module") == "shot_camera"]
    card = [m for m in stations.ui_manifest(caps)["modules"] if m["id"] == "conditioning_shot_camera"][0]
    assert card["nodes"] == [] and "camera_moves" in card["settings"]


def test_an_upscale_whose_page_is_gone_goes_to_the_next_page_until_one_has_its_end(monkeypatch):
    import asyncio
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from client import clip_tools
    made = {"filename": "a_up.mp4", "subfolder": "funui_upscaled", "type": "temp"}
    monkeypatch.setattr(clip_tools, "run_tool", lambda *a, **k: {"media": made})
    pages = {"tab"}

    async def go():
        table = web.RouteTableDef()
        clip_tools.register(table, "", object(), open_pages=lambda: pages)
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            async def post(path, body):
                return await (await c.post("/api/m/render/" + path, json=body)).json()

            async def left(client, tool="upscale"):
                return (await post("tool_jobs/left", {"client": client, "tool": tool}))["jobs"]
            clip = {"filename": "a.mp4", "subfolder": "", "type": "temp"}
            job = (await post("upscale", {"media": clip, "model": "m", "client": "tab", "project_id": "P"}))["job_id"]
            loose = (await post("upscale", {"media": clip, "model": "m"}))["job_id"]           # nobody's project: nothing to put it on
            assert await left("new") == [], "its page is open"
            pages.clear()
            assert await left("new", "interpolate") == [] and await left("") == []
            assert await left("new") == [{"job_id": job, "media": clip, "project_id": "P"}]
            pages.add("new")
            assert await left("third") == [] and len(await left("new")) == 1
            for _ in range(100):
                got = await (await c.get(f"/api/m/render/upscale/{job}")).json()
                if got["state"] == "done":
                    break
                await asyncio.sleep(0.01)
            assert got["media"] == made
            await post(f"tool_jobs/{job}/told", {})
            assert await left("new") == []
            clip_tools.ASKED.pop(loose)
    asyncio.run(go())


def test_a_tool_job_that_waits_for_the_card_tells_the_page_why(monkeypatch):
    import types
    from client import clip_tools
    held, answers = [], [{"state": "queued", "waiting": "A training is using the card."}, {"state": "running"}, {"state": "done", "result": {}}]
    monkeypatch.setattr(clip_tools.time, "sleep", lambda s: held.append(dict(clip_tools.HELD)))
    conn = types.SimpleNamespace(_json=lambda *a: answers.pop(0))
    assert clip_tools._followed(conn, "r1", lambda: None)["state"] == "done"
    assert held == [{}, {"r1": "A training is using the card."}, {}] and clip_tools.HELD == {}


def test_the_client_lists_and_stops_the_tool_jobs_it_still_runs_so_a_reloaded_page_knows():
    import asyncio
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from client import clip_tools

    async def go():
        table = web.RouteTableDef()
        clip_tools.register(table, "", object())
        app = web.Application()
        app.add_routes(table)
        c = TestClient(TestServer(app))
        await c.start_server()
        try:
            clip_tools.TOOL_JOBS.add("job-x")
            clip_tools.TOOL_KINDS["job-x"] = "upscale"
            seen = await (await c.get("/api/m/render/tool_jobs")).json()
            stopped = await (await c.post("/api/m/render/tool_jobs/stop")).json()
            return seen, stopped
        finally:
            clip_tools.TOOL_JOBS.discard("job-x")
            clip_tools.TOOL_KINDS.pop("job-x", None)
            await c.close()
    seen, stopped = asyncio.run(go())
    assert seen == {"running": ["job-x"], "kinds": ["upscale"], "waiting": ""}
    assert stopped == {"stopped": []}          # not a live job here: nothing to stop, and no error


def test_a_download_stops_between_pieces_when_asked_and_keeps_what_arrived(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from client import connection
    data = bytes(range(256)) * 100
    sha = hashlib.sha256(data).hexdigest()
    conn = connection.Connection("http://x")
    conn.chunk = 1000
    asked = []

    def fake(method, path, body=None, headers=None, timeout=0):
        a, b = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        asked.append(a)
        piece = data[a:b + 1]
        return 206, {"Content-Range": f"bytes {a}-{a + len(piece) - 1}/{len(data)}"}, piece
    monkeypatch.setattr(conn, "_request", fake)
    with pytest.raises(connection.DownloadStopped):
        conn.download(sha, tmp_path / "out.bin", should_stop=lambda: len(asked) >= 1)
    part = tmp_path / f".{sha[:16]}.part"
    assert asked == [0] and part.read_bytes() == data[:1000]
    assert conn.download(sha, tmp_path / "out.bin").read_bytes() == data       # the next try picks up from there


def test_a_door_that_drops_a_piece_rests_and_the_main_route_takes_over(tmp_path, monkeypatch):
    import hashlib
    import threading
    from client import connection
    monkeypatch.setattr(connection.time, "sleep", lambda _s: None)
    data = bytes(range(256)) * 200
    sha = hashlib.sha256(data).hexdigest()
    conn = connection.Connection("http://main")
    conn.chunk = 10_000
    conn.add_lane("http://dead", alive=lambda: False, key="k")
    conn.add_lane("http://door/", key="k")
    used, lock, failed = [], threading.Lock(), {"once": True}

    def fake(method, path, body=None, headers=None, timeout=0, base=None):
        a, b = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        with lock:
            used.append(base or "http://main")
            if base == "http://door" and len(used) > 2 and failed["once"]:
                failed["once"] = False
                raise connection.ServerError(0, "the door dropped")
        piece = data[a:b + 1]
        return 206, {"Content-Range": f"bytes {a}-{a + len(piece) - 1}/{len(data)}"}, piece
    monkeypatch.setattr(conn, "_request", fake)
    assert conn.download(sha, tmp_path / "o.bin").read_bytes() == data
    assert {"http://door", "http://main"} == set(used)


def test_a_direct_door_takes_every_piece_and_sends_its_own_key(tmp_path, monkeypatch):
    import hashlib
    from client import connection
    data = bytes(range(256)) * 200
    sha = hashlib.sha256(data).hexdigest()
    conn = connection.Connection("http://main", key="mainkey")
    conn.chunk = 10_000
    conn.add_lane("http://direct:8191", key="doorkey")
    seen = []

    def fake(method, path, body=None, headers=None, timeout=0, base=None):
        seen.append(base)
        a, b = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        piece = data[a:b + 1]
        return 206, {"Content-Range": f"bytes {a}-{a + len(piece) - 1}/{len(data)}"}, piece
    monkeypatch.setattr(conn, "_request", fake)
    assert conn.download(sha, tmp_path / "o.bin").read_bytes() == data
    assert set(seen) == {"http://direct:8191"}


def test_progress_is_said_while_a_live_part_is_still_downloading(tmp_path, monkeypatch):
    """A streamed run's parts come down in the background: the progress shown keeps moving while one is on its way."""
    import threading
    import time
    release = threading.Event()

    class Slow(FakeConn):
        def download(self, sha, dest):
            release.wait(5)
            dest.write_bytes(b"mov")
            return dest
    session = FakeSession()
    session.conn = Slow()
    events = []
    r = runs_mod.Runs(tmp_path, lambda: session, events.append)
    r.stop.set()                                           # driven by hand below
    try:
        with r.lock:
            r.jobs["j1"] = {"seen": {"state": "running"}, "outputs": None, "extra": {}, "client": ""}
        partial = {"kind": "video", "parts": ["a" * 64], "n": 1, "frames": 10, "total": 30}
        started = time.monotonic()
        r._update("j1", {"state": "running", "progress": {"done": 9, "total": 24}, "partial": partial})
        r._update("j1", {"state": "running", "progress": {"done": 10, "total": 24}, "partial": partial})
        assert time.monotonic() - started < 1.0, "the progress waited for the download"
        done = [e["data"]["progress"]["done"] for e in events if e["data"].get("progress")]
        assert done[-1] == 10
    finally:
        release.set()
        r._wait_live("j1")


def test_freeze_switched_off_in_the_menu_is_not_undone_by_an_older_on_in_the_station():
    import json
    slots = [{"id": "settings", "node": stations.SETTINGS, "inputs": {"settings": json.dumps({"taste": {"key": "default", "freeze": False}})}},
             {"id": "taste", "node": stations.TASTE, "inputs": {"key": "", "freeze": True}}]
    assert stations.taste_of(slots) == {"key": "default", "freeze": False}
    slots[1]["inputs"]["key"] = "style"
    assert stations.taste_of([slots[1]]) == {"key": "style", "freeze": True}, "with no menu value the station's own one counts"


def test_a_taste_key_kept_on_an_old_station_moves_to_the_settings():
    old = {"id": "taste", "node": stations.TASTE, "inputs": {"key": "style", "freeze": False}}
    tree = {"id": "settings", "node": stations.SETTINGS, "inputs": {"settings": '{"sharpness": {"enabled": true}}'}}
    for slots in ([tree, old], [old]):
        now = stations.regroup(slots, {})
        assert [s["node"] for s in now] == [stations.SETTINGS]
        assert stations.taste_of(now) == {"key": "style", "freeze": False}
    assert stations.tree_of(stations.regroup([tree, old], {}))["sharpness"] == {"enabled": True}
    assert stations.taste_of(stations.regroup([dict(old, inputs={"key": ""})], {})) is None
    assert not any(s["id"] == "taste" for s in stations.slots_for("h3", {"families": catalog.family_decls()}))


def test_a_module_that_fails_a_run_stays_off_until_it_is_released(tmp_path, monkeypatch):
    from core import config, control
    monkeypatch.setattr(config, "QUARANTINE_FILE", tmp_path / "q.json")
    control._mem.clear()
    assert stations.hold_failed({"module": "full_control", "reason": "boom"}) is True
    assert stations.hold_failed({"module": "full_control", "reason": "boom"}) is False          # said once
    assert stations.hold_failed({"module": "two_stage", "reason": "CUDA out of memory"}) is False       # not the module's fault
    assert stations.hold_failed({"module": "model", "reason": "x"}) is False
    assert stations.hold_failed({"reason": "x"}) is False
    caps = _every_module()
    man = stations.ui_manifest(caps)
    assert man["control"]["full_control"]["quarantine"]["reason"] == "boom"
    assert "full_control" in stations.switched_off({}, caps)
    assert control.release("full_control") is True
    assert "quarantine" not in stations.ui_manifest(caps)["control"]["full_control"]
    assert "full_control" not in stations.switched_off({}, caps)


def test_a_failing_station_module_with_a_switch_is_held_too():
    from core import control
    assert stations.hold_failed({"module": "sla", "reason": "kernel crashed"}) is True
    assert "sla" in control.held()
    control.release("sla")


def test_turning_back_on_a_module_that_is_not_held_is_not_an_error():
    from core import control
    assert control.release("never_held") is True


def test_a_module_the_server_does_not_have_is_not_switched_off_as_failed():
    from core import control
    assert stations.hold_failed({"module": "sla", "reason": "The module sla is not on this server."}) is False
    assert "sla" not in control.held()


def test_a_list_of_switched_off_modules_in_the_wrong_shape_is_set_aside_and_said(tmp_path, monkeypatch):
    from core import config, control
    path = tmp_path / "q.json"
    monkeypatch.setattr(config, "QUARANTINE_FILE", path)
    control._mem.clear()
    path.write_text('["sla", "shot_camera"]', encoding="utf-8")
    assert control.held() == {}
    assert (tmp_path / "q.json.bad").exists() and not path.exists()


def test_a_page_from_another_site_cannot_drive_the_app(tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from client.web import Backend, build_app
    backend = Backend(tmp_path, tmp_path / "install", finder=lambda *a, **k: None)

    async def go():
        async with TestClient(TestServer(build_app(backend))) as client:
            host = f"{client.server.host}:{client.server.port}"
            other = await client.post("/fun/api/control/release", json={"id": "sla"}, headers={"Origin": "https://evil.example"})
            own = await client.post("/fun/api/control/release", json={"id": "sla"}, headers={"Origin": f"http://{host}"})
            plain = await client.post("/fun/api/control/release", json={"id": "sla"})
            sandbox = await client.post("/fun/api/control/release", json={"id": "sla"}, headers={"Origin": "null"})
            rebound = await client.post("/fun/api/control/release", json={"id": "sla"}, headers={"Host": "evil.example:8189", "Origin": "http://evil.example:8189"})
            peek = await client.get("/fun/api/git/status?remote=0", headers={"Origin": "https://evil.example"})
            return other.status, own.status, plain.status, sandbox.status, rebound.status, peek.status
    other, own, plain, sandbox, rebound, peek = asyncio.run(go())
    assert (other, own, plain, sandbox, rebound, peek) == (403, 200, 200, 403, 403, 403)


def test_a_full_disk_while_copying_a_result_is_not_taken_for_a_lost_line(tmp_path):
    import errno
    r = runs_mod.Runs.__new__(runs_mod.Runs)
    r.lock = threading.RLock()
    r.jobs = {"j": {}}
    assert r._line_down(OSError(errno.ENOSPC, "No space left"), "j") is False
    assert r._line_down(ConnectionResetError("reset"), "j") is True


def test_one_broken_entry_in_the_switched_off_list_does_not_bring_the_others_back_on(tmp_path, monkeypatch):
    from core import config, control
    path = tmp_path / "q.json"
    monkeypatch.setattr(config, "QUARANTINE_FILE", path)
    control._mem.clear()
    path.write_text('{"sla": {"reason": "boom", "when": "now"}, "shot_camera": "broken"}', encoding="utf-8")
    assert list(control.held()) == ["sla"]
    assert (tmp_path / "q.json.bad").exists() and path.exists()


def test_a_bad_disk_or_a_missing_folder_is_not_taken_for_a_lost_line():
    import errno
    r = runs_mod.Runs.__new__(runs_mod.Runs)
    r.lock = threading.RLock()
    r.jobs = {"j": {}}
    assert r._line_down(OSError(errno.EIO, "I/O error"), "j") is False
    assert r._line_down(FileNotFoundError(errno.ENOENT, "gone"), "j") is False
    assert r._line_down(OSError(errno.ECONNRESET, "reset"), "j") is True


def test_a_broken_entry_in_the_switched_off_list_is_copied_aside_once(tmp_path, monkeypatch):
    from core import config, control
    path = tmp_path / "q.json"
    monkeypatch.setattr(config, "QUARANTINE_FILE", path)
    control._mem.clear()
    path.write_text('{"sla": {"reason": "boom", "when": "now"}, "shot_camera": "broken"}', encoding="utf-8")
    for _ in range(4):
        control.held()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["q.json", "q.json.bad"]


def test_a_picked_file_the_backend_has_not_read_yet_is_waited_for_not_called_missing():
    caps = dict(CAPS, models=[{"name": "sd15.safetensors", "kind": "checkpoint", "sha256": None}])
    answer = stations.plan(stations.slots_for("sd15", caps), caps)
    assert not answer["queueable"]
    assert any("still being read" in r for r in answer["incomplete"])
    assert not any("none is picked" in r for r in answer["incomplete"])


def test_a_picked_file_that_is_gone_from_the_backend_is_named():
    has = dict(CAPS, models=[{"name": "sd15.safetensors", "kind": "checkpoint", "sha256": "a" * 64}])
    slots = stations.slots_for("sd15", has)
    gone = dict(CAPS, models=[{"name": "other.safetensors", "kind": "checkpoint", "sha256": "b" * 64}])
    said = stations.plan(slots, gone)["incomplete"]
    assert any("sd15.safetensors is not on the backend any more" in r for r in said) and not any("none is picked" in r for r in said)


def test_h3_unavailable_controls_follow_real_compiler_requirements_even_offline():
    families = catalog.family_decls()
    for caps in ({}, {"families": families}):
        cards = {m["id"]: m for m in stations.ui_manifest(caps)["modules"]}
        hidden = {i for i, m in cards.items() if "h3" in m.get("unavailable_for", [])}
        assert hidden == set(), "every part the editor offers can run on H3"
        assert {"sharpness", "trajectory_guidance", "block_repeat"} <= cards.keys()
        assert cards.keys().isdisjoint(stations.HIDDEN_MODIFIERS)


def test_a_part_the_model_cannot_run_is_marked_for_h3(monkeypatch):
    monkeypatch.setattr(stations, "_usable", lambda decl, model: decl.id != "block_repeat")
    cards = {m["id"]: m for m in stations.ui_manifest({})["modules"]}
    assert [i for i, m in cards.items() if m.get("unavailable_for")] == ["block_repeat"]


def test_every_part_the_plan_would_leave_out_for_a_model_is_not_offered_for_it():
    offered = {m["id"]: m for m in stations.ui_manifest({})["modules"]}
    decls = catalog.module_decls()
    seen = 0
    for family, model in catalog.family_decls().items():
        for module_id, decl in decls.items():
            card = offered.get(stations.UI_IDS.get(module_id, module_id))
            if card is None or decl["side"] not in ("server", "both"):
                continue
            fits = set(decl.get("requires") or ()) <= set(model["traits"])
            assert (family in card.get("unavailable_for", [])) is not fits, (family, module_id)
            seen += not fits
    assert seen > 10


def test_block_repeat_reaches_the_plan_on_h3():
    caps = dict(CAPS, families=catalog.family_decls(), models=[
        {"name": n, "kind": k, "sha256": c * 64} for n, k, c in
        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "audio_vae", "e"))])
    slots, _ = stations.apply_inputs(stations.slots_for("h3", caps), {"prompt": {"text": "x"}})
    held = next(s for s in slots if s.get("hidden"))["inputs"]
    held["settings"] = json.dumps({"block_repeat": {"enabled": True, "blocks": "31-40"}})
    answer = stations.plan(slots, caps)
    assert answer["queueable"], answer["incomplete"]
    assert any(s["module"] == "block_repeat" for s in answer["prompt"]["plan"])
    assert answer["prompt"]["settings"]["block_repeat"]["blocks"] == "31-40"


def test_only_unproven_modifiers_are_hidden():
    for shown in ("shadow_negative",):
        assert shown not in stations.HIDDEN_MODIFIERS
    for hidden in ("prompt_markup", "alg", "attention_temperature", "token_merge", "momentum", "velocity_bias", "stas", "dynashift", "run_meter", "attention_bandit", "turbo_sampler", "noise_merge", "sharpen", "output_guidance", "explore_first_step"):
        assert hidden in stations.HIDDEN_MODIFIERS


def test_a_chosen_weight_format_stays_in_the_plan_while_the_backend_restarts():
    caps = {"families": {"newmodel": {"weights": ["int8"]}}, "providers": {}}
    assert stations.declared_weights("newmodel", caps) == {"int8"}
    assert stations.weight_choices("newmodel", caps) == ["stored"]            # the menu waits for the backend's answer


def test_the_log_says_why_a_run_was_lost(tmp_path):
    import types
    from client.connection import ServerError
    from core import log

    def job(jid):
        raise ServerError(404, "no such job")
    r = runs_mod.Runs(tmp_path, lambda: types.SimpleNamespace(conn=types.SimpleNamespace(job=job)), lambda e: None)
    r.close()
    r._say = lambda jid: None
    r.jobs["lostrun1"] = {"seen": {"state": "running"}, "outputs": None}
    r._beat()
    assert any("lostrun1 failed" in e["message"] and "does not know this run" in e["message"] for e in log.history())


def test_a_result_that_met_a_full_disk_is_fetched_again_once_there_is_room(tmp_path):
    import errno
    import types
    full = [True]

    class Conn:
        last_download = None

        def job(self, jid):
            return {"id": jid, "state": "done", "results": {"video": ["a" * 64]}}

        def download(self, sha, path):
            if full[0]:
                raise OSError(errno.ENOSPC, "No space left on device")
            Path(path).write_bytes(b"clip")
    session = types.SimpleNamespace(conn=Conn())
    r = runs_mod.Runs(tmp_path, lambda: session, lambda e: None)
    r.close()
    r.FULL_WAIT = 0.0
    r.jobs["j"] = {"seen": {"state": "running"}, "outputs": None}
    said = []
    r._say = lambda jid: said.append(r.jobs[jid]["seen"]["state"])
    r._beat()
    assert r.jobs["j"]["seen"]["state"] == "failed" and "Free some room" in r.jobs["j"]["seen"]["error"]["message"]
    r._beat()
    from core import log
    assert sum("Free some room" in e["message"] for e in log.history()) == 1        # the Log says it, and only once
    full[0] = False
    r._beat()
    assert r.jobs["j"]["seen"]["state"] == "done" and r.jobs["j"]["outputs"]["video"] and said[-1] == "done"
    assert "fetch_again" not in r.jobs["j"]


def test_a_second_app_on_the_same_folder_leaves_the_first_ones_results(tmp_path):
    import subprocess
    import sys
    from client import web
    (tmp_path / "temp").mkdir()
    (tmp_path / "temp" / "left.mp4").write_bytes(b"x")
    web.build_app(web.Backend(tmp_path, tmp_path / "i", finder=lambda *a, **k: None))
    assert not (tmp_path / "temp" / "left.mp4").exists()                  # alone: yesterday's results go
    (tmp_path / "temp" / "now.mp4").write_bytes(b"x")
    code = "import sys; from pathlib import Path; from client import web; from shared import alone; p = Path(sys.argv[1]); print(alone.take(p, 'app')); web.build_app(web.Backend(p, p / 'i'))"
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=Path(web.__file__).parents[1])
    assert "False" in out.stdout, out.stderr
    assert (tmp_path / "temp" / "now.mp4").exists()


def test_a_full_disk_while_joining_a_streamed_video_counts_as_a_full_disk(tmp_path, monkeypatch):
    import errno
    import types
    from core import video_pipe

    def full(*_a):
        raise video_pipe.ClipError("the video could not be finished here: Error writing trailer: No space left on device")
    monkeypatch.setattr(video_pipe, "join_files", full)
    r = runs_mod.Runs(tmp_path, lambda: None, lambda e: None)
    r.close()
    session = types.SimpleNamespace(conn=types.SimpleNamespace(download=lambda sha, path: Path(path).write_bytes(b"x")))
    with pytest.raises(OSError) as got:
        r._join_parts(session, "j", ["a" * 64], tmp_path / "whole.mp4", tmp_path / "whole.part")
    assert got.value.errno == errno.ENOSPC


def test_a_run_whose_answer_was_lost_is_asked_again(monkeypatch):
    from client import connection
    conn = connection.Connection("http://127.0.0.1:1")
    monkeypatch.setattr(connection.time, "sleep", lambda s: None)
    answers = [connection.ServerError(0, "cut"), {"job": {"id": "j"}}]

    def answer(*_a, **_k):
        got = answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got
    monkeypatch.setattr(conn, "_json", answer)
    assert conn.submit({})["job"]["id"] == "j"
    answers[:] = [connection.ServerError(503, "busy"), {"job": {}}]
    with pytest.raises(connection.ServerError):              # a real answer is not asked for twice
        conn.submit({})


def test_a_live_preview_that_met_a_full_disk_rests_before_the_next_try(tmp_path, monkeypatch):
    import errno
    import types
    from core import log
    tries, said = [], []

    def full(*_a):
        tries.append(1)
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(log, "warning", lambda *a: said.append(a))
    r = runs_mod.Runs(tmp_path, lambda: types.SimpleNamespace(conn=None), lambda e: None)
    r.close()
    r._join_parts = full
    r.jobs["j"] = {"seen": {"state": "running"}, "outputs": None}
    for _ in range(3):
        assert r._fetch_live("j", {"n": 1, "parts": ["a"], "kind": "video"}) is False
    assert len(tries) == 1 == len(said)
    r.jobs["j"]["live_rest"] = 0
    r._fetch_live("j", {"n": 2, "parts": ["a"], "kind": "video"})
    assert len(tries) == 2 and len(said) == 1


def test_a_port_in_use_is_said_instead_of_an_address_that_is_not_ours(tmp_path, capsys):
    import socket
    from client import web
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        with pytest.raises(SystemExit, match="in use"):
            web.serve(held.getsockname()[1], tmp_path, tmp_path / "i", open_browser=False)
    assert "open at" not in capsys.readouterr().out


def test_a_run_the_backend_may_have_taken_without_answering_is_followed(tmp_path, monkeypatch):
    from client.connection import ServerError
    from shared.manifest import job_id
    monkeypatch.setattr(runs_mod, "POLL", 0.02)
    session, name = FakeSession(), job_id({"x": 1})
    session.conn.jobs[name] = {"id": name, "state": "queued", "progress": {}, "results": {}, "error": None}

    def silent(manifest):
        raise ServerError(0, "no answer", lost=silent.lost)
    session.conn.submit = silent
    r = runs_mod.Runs(tmp_path, lambda: session, lambda e: None)
    try:
        silent.lost = True
        assert r.submit({"x": 1}, "c1") == name and r.wait(name, 5)["state"] == "done"
        silent.lost = False                       # never reached: nothing to follow
        with pytest.raises(ServerError):
            r.submit({"x": 2}, "c1")
    finally:
        r.close()


def test_the_length_role_carries_the_frame_counts_and_rate_the_model_makes():
    slots = stations.slots_for("h3", CAPS)
    role = next(r for s in slots if s["id"] == "size" for r in s["roles"] if r.get("drives") == "frames")
    assert (role["grid"], role["fps"]) == ([17, 5], 24)


def test_the_untouched_clip_is_kept_beside_the_finished_one_and_is_no_result_of_its_own(tmp_path):
    from core import video_pipe

    class Conn:
        def download(self, sha, dest):
            dest.write_bytes(sha.encode())
            return dest
    cache = tmp_path / "cache"
    r = runs_mod.Runs(cache, lambda: types.SimpleNamespace(conn=Conn()), lambda e: None)
    done, clean = "a" * 64, "b" * 64
    try:
        r.jobs["j"] = {"seen": {}, "outputs": None, "extra": {}, "client": ""}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(video_pipe, "comfy_dir", lambda kind: str(cache))
            r._fetch("j", {"state": "done", "results": {"video": [done], "clean": [clean]}})
            name = r.jobs["j"]["outputs"]["video"][0]["filename"]
            assert len(r.jobs["j"]["outputs"]["video"]) == 1 and name.startswith(done)
            assert video_pipe.raw_of({"filename": name}) == {"filename": clean + ".mp4", "subfolder": "", "type": "temp"}
    finally:
        r.close()


def test_a_run_is_asked_to_keep_its_untouched_frames_only_when_a_look_and_continuity_meet():
    import copy
    import engine.modules.output_save as look
    from shared.contract import read, validate
    caps = {**copy.deepcopy(CAPS), "modules": ["output_save"], "module_decls": {"output_save": validate(read(look)).to_public()},
            "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]}
    slots, _ = stations.apply_inputs(stations.slots_for("h3", caps), {"prompt": {"text": "a lamp"}})

    def asked(tree):
        next(s for s in slots if s["node"] == stations.SETTINGS)["inputs"]["settings"] = json.dumps(tree)
        return stations.plan(slots, caps)["prompt"].get("keep_clean", False)
    assert asked({"output_save": {"saturation": 0.5}}) is True
    assert asked({"output_save": {"saturation": 0.5}, "continuity": {"carry": False}}) is False


def _streamed_failure(tmp_path, monkeypatch, download):
    from core import video_pipe
    joined = []
    monkeypatch.setattr(video_pipe, "join_files", lambda files, dest, folder: (joined.append([f.read_bytes() for f in files]), Path(dest).write_bytes(b"whole")))
    r = runs_mod.Runs(tmp_path / "cache", lambda: types.SimpleNamespace(conn=types.SimpleNamespace(download=download)), lambda e: None)
    r.jobs["j"] = {"seen": {"state": "running"}, "outputs": None, "extra": {}, "client": "", "learning": {"kinds": {}}, "live": {"filename": "x"}}
    job = {"state": "failed", "error": {"stage": "sample", "module": "", "reason": "out of memory"}, "results": {"video_parts": ["a" * 64, "b" * 64]}, "captures": {"m": {}}}
    return r, job, joined


def test_a_streamed_run_that_fails_late_brings_the_chunks_it_finished(tmp_path, monkeypatch):
    r, job, joined = _streamed_failure(tmp_path, monkeypatch, lambda sha, dest: dest.write_bytes(sha[:1].encode()))
    try:
        seen = []
        r.on_event = lambda e: seen.append(e["data"])
        with r.lock:
            r.jobs["j"]["seen"] = dict(job)
        assert r.get("j")["state"] == "done" and r.get("j")["outputs"] is None, "until the clip is here the page shows the transfer, not the failure"
        r.jobs["j"]["seen"] = {"state": "running"}
        r._update("j", job)
        got = r.get("j")
        assert got["state"] == "failed" and got["error"]["message"] == "out of memory" and joined == [[b"a", b"b"]]
        assert [v["filename"] for v in got["outputs"]["video"]] == ["j-whole.mp4"] and seen[-1]["outputs"]["video"]
        assert "captures" not in r.jobs["j"]["seen"]
    finally:
        r.close()


def test_a_failed_runs_own_reason_is_kept_when_its_finished_part_cannot_be_brought(tmp_path, monkeypatch):
    def gone(sha, dest):
        raise ServerError(404, "no such file")
    from client.connection import ServerError
    r, job, _joined = _streamed_failure(tmp_path, monkeypatch, gone)
    try:
        r._update("j", job)
        got = r.get("j")
        assert got["state"] == "failed" and got["error"]["message"].startswith("out of memory") and "could not be brought" in got["error"]["message"]
    finally:
        r.close()


def test_a_module_that_says_what_to_change_stays_on_and_one_that_broke_sits_out_with_a_note(tmp_path, monkeypatch):
    from core import control
    held = {}
    monkeypatch.setattr(control, "held", lambda: dict(held))
    monkeypatch.setattr(control, "hold", lambda m, why: held.setdefault(m, {"reason": why}) is not None)
    assert stations.hold_failed({"module": "two_stage", "reason": "pick another file", "refused": True}) is False and not held
    assert stations.hold_failed({"module": "two_stage", "reason": "KeyError: 1"}) is True and "two_stage" in held
    caps = {**CAPS, "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                                (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]}
    slots, _ = stations.apply_inputs(stations.slots_for("h3", caps), {"prompt": {"text": "a lamp"}})
    tree = next(s for s in slots if s["node"] == stations.SETTINGS)["inputs"]
    tree["settings"] = json.dumps({"two_stage": {"enabled": True}})
    assert any("sits out" in n and "Turn it back on" in n for n in stations.plan(slots, caps)["notes"])
    tree["settings"] = json.dumps({"two_stage": {"enabled": False}})
    assert not any("sits out" in n for n in stations.plan(slots, caps)["notes"])


def test_upscale_of_a_streamed_video_uses_the_pieces_the_backend_holds(tmp_path, monkeypatch):
    from client import clip_tools
    from client.connection import ServerError
    from core import video_pipe
    monkeypatch.setattr(video_pipe, "comfy_dir", lambda kind: str(tmp_path))
    monkeypatch.setattr(clip_tools.time, "sleep", lambda s: None)
    monkeypatch.setattr(video_pipe, "join_files", lambda files, dest, folder: Path(dest).write_bytes(b"".join(f.read_bytes() for f in files)))
    (tmp_path / "v.mp4").write_bytes(b"clip")
    video_pipe.note_parts("v.mp4", ["a" * 64, "b" * 64])
    asked, uploaded, holds = [], [], {"pieces": True}

    class Conn:
        def _json(self, method, path, body=None):
            if path == "/api/tools/run":
                asked.append(body)
                if body.get("shas") and not holds["pieces"]:
                    raise ServerError(400, "The server no longer holds all the pieces")
                return {"job_id": "r"}
            made = asked[-1].get("shas")
            return {"state": "done", "result": {"sha": "c", **({"shas": ["x", "y"]} if made else {})}}

        def upload(self, path, sha, should_stop=None):
            uploaded.append(sha)

        def download(self, sha, dest, should_stop=None):
            Path(dest).write_bytes(sha.encode())
    backend = types.SimpleNamespace(session=types.SimpleNamespace(conn=Conn()))
    media = {"filename": "v.mp4", "subfolder": "", "type": "temp"}
    read = lambda got: (tmp_path / got["media"]["subfolder"] / got["media"]["filename"]).read_bytes()        # noqa: E731
    assert read(clip_tools.run_tool(backend, "upscale", media, "m", {})) == b"xy" and not uploaded
    assert not list((tmp_path / "funui_upscaled").glob(".*"))
    assert read(clip_tools.run_tool(backend, "interpolate", media, "", {})) == b"c" and len(uploaded) == 1 and "shas" not in asked[-1]      # needs both pictures at a seam
    holds["pieces"] = False
    here = []
    assert read(clip_tools.run_tool(backend, "upscale", media, "m", {}, on_here=lambda *shas: here.extend(shas))) == b"c" and len(uploaded) == 2
    assert here == [uploaded[-1], "c"]                       # the result that went back up, and the one that came of it


def test_freeze_without_a_taste_key_does_not_stop_a_run():
    slots, _ = stations.apply_inputs(stations.slots_for("sd15", CAPS), {"prompt": {"text": "a cat"}, "settings": {"settings": json.dumps({"taste": {"freeze": True}})}})
    answer = stations.plan(slots, CAPS)
    assert not any("Taste key" in str(why) for why in answer["incomplete"])
    assert answer["prompt"]["taste"] == {"key": "", "freeze": True}


def test_a_streamed_run_whose_backend_died_keeps_the_chunks_that_are_here(tmp_path, monkeypatch):
    from core import video_pipe
    monkeypatch.setattr(video_pipe, "join_files", lambda have, out, cache: out.write_bytes(b"".join(p.read_bytes() for p in have)))
    r = runs_mod.Runs(tmp_path, FakeSession, lambda e: None)
    r.close()
    parts = ["a" * 64, "b" * 64, "c" * 64]
    r.jobs["j1"] = {"extra": {}, "client": "", "outputs": None, "seen": {"state": "running", "partial": {"kind": "video", "parts": parts, "n": 3}}}
    for sha in parts[:2]:                                      # the third was still on the backend
        r._piece("j1", sha).write_bytes(sha[:1].encode())
    r._update("j1", {"state": "failed", "error": {"reason": "The server stopped while this job was running."}})
    got = r.get("j1")
    assert got["state"] == "failed" and "server stopped" in got["error"]["message"]
    assert r.file(got["outputs"]["video"][0]["filename"]).read_bytes() == b"ab"
    r._update("j1", {"state": "done", "results": {"video": ["d" * 64]}})          # it was only on another backend: the whole of it replaces the part
    assert r.get("j1")["outputs"]["video"][0]["filename"].startswith("d" * 64)


def test_the_decode_only_vae_offers_and_takes_only_video_decoders_for_h3():
    caps = _every_module()
    files = [("video.safetensors", "1", ["h3:video_vae"]), ("image.safetensors", "2", ["h3_image:video_vae"]), ("sound.safetensors", "3", ["h3:audio_vae"])]
    caps = {**caps, "models": caps["models"] + [{"name": n, "kind": "vae", "sha256": c * 64, "fits": f} for n, c, f in files]
            + [{"name": "untold.safetensors", "kind": "vae", "sha256": "4" * 64}]}
    decl = stations.modules(caps)["decode_vae"]
    assert [f["name"] for f in stations._model_files("vae", caps, decl.settings["file"]["fits"]) if f["name"].split(".")[0] in ("video", "image", "sound", "untold")] \
        == ["video.safetensors", "untold.safetensors"]
    problems = []
    assert stations._file_value("2" * 64, decl.settings["file"], caps, "decode_vae", decl, problems) == ""
    assert problems == ["Decode-only VAE: image.safetensors is made for another part or model. Pick another file for Decode-only VAE, or none."]


def test_module_pairs_that_cannot_run_are_refused_before_the_run():
    caps = _every_module()
    decls = stations.modules(caps)
    ids = set(decls)
    for decl in decls.values():
        for clash in decl.clashes:
            other = decls[clash["with"]]                                        # a real module, and settings and values it really has
            for own, when in ((decl, clash.get("when")), (other, clash.get("with_when"))):
                for key, want in (when or {}).items():
                    spec = own.settings[key]
                    if spec["type"] == "enum":
                        assert want in [o["value"] for o in spec["options"]]
    assert {c["with"] for c in decls["streaming"].clashes} == {"two_stage", "few_step"} <= ids


def test_the_carried_last_frame_is_marked_in_the_job(tmp_path, monkeypatch):
    from core import media
    file = tmp_path / "frame.png"
    file.write_bytes(b"a picture")
    monkeypatch.setattr(media, "path_for", lambda mid: file)
    caps = {**CAPS, "families": {**CAPS["families"], "h3": {**CAPS["families"]["h3"], "traits": ["video_stream", "audio_stream", "start_picture", "references"]}},
            "models": CAPS["models"] + [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                        (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"), ("av", "vae", "e"))]}
    fresh = stations.slots_for("h3", caps)
    slots, _ = stations.apply_inputs(fresh, {"prompt": {"text": "a lamp"}, "reference_1": {"media_id": "a"}, "reference_2": {"media_id": "b", "carried": True}})
    sent = stations.plan(slots, caps)["prompt"]["inputs"]["media"]
    assert "carried" not in sent["reference_1"][0] and sent["reference_2"][0]["carried"] is True
    assert not stations.needs_rebuild(fresh, slots)


def test_a_picked_file_is_never_swapped_for_another_of_the_same_name():
    caps = {**CAPS, "models": [dict(f) for f in CAPS["models"]]}
    slots, _ = stations.apply_inputs(stations.slots_for("sd15", caps), {"prompt": {"text": "an apple"}})
    name = slots[0]["inputs"]["denoiser"]
    mine = next(f for f in caps["models"] if f["name"] == name)
    mine["also"] = [name, f"a/{name}"]
    twin = {**mine, "sha256": "f" * 64, "name": f"b/{name}", "also": [name, f"b/{name}"]}
    caps["models"].append(twin)
    mine["name"] = f"a/{name}"
    answer = stations.plan(slots, caps)
    assert not answer["queueable"] and [r for r in answer["incomplete"]] == [stations.project_of(slots, caps)["several"]["denoiser"]]
    project = stations.project_of(slots, caps)
    assert "denoiser" not in project["model"]["files"] and "2 different files" in project["several"]["denoiser"]
    slots[0]["inputs"]["denoiser"] = f"a/{name}"
    assert stations.project_of(slots, caps)["model"]["files"]["denoiser"]["sha256"] == mine["sha256"]
    caps["models"].remove(twin)
    mine["name"] = name                                            # alone again under the short name: still the same file
    assert stations.project_of(slots, caps)["model"]["files"]["denoiser"]["sha256"] == mine["sha256"]
    assert stations.slots_for("sd15", caps, {"model": slots[0]["inputs"]})[0]["inputs"]["denoiser"] == name


def test_every_picked_module_file_is_found_again_when_its_twin_comes_or_goes():
    """Each setting that picks a file, of every module: a saved name keeps meaning the same file, and is refused as unclear when it could mean two."""
    seen = 0
    for module_id, decl in stations.modules({}).items():
        for key, spec in decl.settings.items():
            if spec["type"] != "model":
                continue
            seen += 1
            fits = {"fits": [spec["fits"]]} if spec.get("fits") else {}
            mine = {"name": "a/x.safetensors", "kind": spec["kind"], "sha256": "a" * 64, "also": ["x.safetensors", "a/x.safetensors"], **fits}
            twin = {**mine, "name": "b/x.safetensors", "sha256": "b" * 64, "also": ["x.safetensors", "b/x.safetensors"]}
            alone = {**mine, "name": "x.safetensors"}
            for models, value, want, said in (([mine, twin], "x.safetensors", "", "2 different files"), ([mine, twin], "a/x.safetensors", "a" * 64, ""),
                                              ([alone], "a/x.safetensors", "a" * 64, ""), ([alone], "b/x.safetensors", "", "not among"), ([mine, twin], "b" * 64, "b" * 64, "")):
                problems = []
                assert stations._file_value(value, spec, {"models": models}, "here", decl, problems) == want, (module_id, key, value)
                assert (said in problems[0]) if said else not problems, (module_id, key, problems)
            assert stations._listed_names({key: "a/x.safetensors"}, decl, {"models": [alone]}) == {key: "x.safetensors"}
            assert stations._listed_names({key: "x.safetensors"}, decl, {"models": [mine, twin]}) == {key: "x.safetensors"}
    assert seen > 5


@pytest.mark.parametrize("old, steering, ideas", [
    ({"enabled": True, "ideas_only": False, "full_dictionary": True}, True, True),
    ({"enabled": True, "ideas_only": True, "force": True}, False, True),
    ({"enabled": True, "force": True}, True, False),
    ({"enabled": False, "ideas_only": True}, False, False)])
def test_a_project_from_before_ideas_had_a_switch_keeps_working_the_same(old, steering, ideas):
    import json
    def slots(tree):
        return [{"id": "settings", "node": stations.SETTINGS, "inputs": {"settings": json.dumps(tree)}}]
    now = stations.tree_of(stations.regroup(slots({"attention_steering": old, "_off": {"modules": ["attention_steering"]}}), {}))
    assert now["attention_steering"]["enabled"] is steering and now["ideas"]["enabled"] is ideas
    assert now["ideas"]["full_dictionary"] is old.get("full_dictionary", False) and now["_off"]["modules"] == ["attention_steering", "ideas"]
    assert "ideas_only" not in now["attention_steering"]
    assert stations.tree_of(stations.regroup(slots(now), {})) == now
    new = {"attention_steering": {"enabled": True}, "ideas": {"enabled": False}}
    assert stations.tree_of(stations.regroup(slots(new), {})) == new


def test_stop_with_no_backend_ends_the_run_and_is_passed_on_when_it_is_back(tmp_path):
    stopped = []

    class Conn:
        def job(self, jid):
            return {"id": jid, "state": "running"}

        def cancel(self, jid, soft=True):
            stopped.append((jid, soft))
            return {"id": jid, "state": "cancelled"}

    now = [None]
    r = runs_mod.Runs(tmp_path, lambda: now[0], lambda e: None)
    try:
        r.jobs["j"] = {"client": "c", "extra": {}, "seen": {"id": "j", "state": "running"}, "outputs": None}
        assert r.cancel("j") is True and r.get("j")["state"] == "failed" and "could not be stopped" in r.get("j")["error"]["message"]
        assert r.cancel("j") is False and not stopped
        r._beat()
        now[0] = type("S", (), {"conn": Conn()})()
        r._beat()
        r._beat()
        assert stopped == [("j", True)] and r.get("j")["state"] == "cancelled"
    finally:
        r.close()


@pytest.mark.parametrize("old,new", [(True, "only"), (False, None)])
def test_the_old_only_ideas_switch_becomes_a_way_of_using_ideas(old, new):
    slots = [{"node": stations.SETTINGS, "inputs": {"settings": json.dumps({"ideas": {"enabled": True, "only_tensor": old}})}}]
    got = json.loads(stations._ideas_use(slots)[0]["inputs"]["settings"])["ideas"]
    assert "only_tensor" not in got and got.get("use") == new


def test_a_model_brings_its_own_sampling_and_never_keeps_one_it_lacks():
    defaults = {"seed": 0, "steps": 8, "sampler": "euler", "schedule": "ltx_distilled", "cfg": 1.0}
    old = {"seed": 41, "steps": 4, "sampler": "dflow_ord1", "schedule": "h3_balanced", "cfg": 1.0, "shift": 5.0}
    assert stations.sampling_for("ltx", old, defaults, another=True) == dict(defaults, seed=41)
    stayed = stations.sampling_for("ltx", dict(old, steps=12), defaults)
    assert (stayed["steps"], stayed["sampler"], stayed["schedule"]) == (12, "euler", "ltx_distilled")
    assert stations.sampling_for("ltx", dict(old, sampler="consistency"), defaults)["sampler"] == "consistency"


@pytest.mark.parametrize("strengths, off, blocks", [
    ((1.0, 1.0), [], True),
    ((0.0, 1.0), [], True),                 # the text encoder still reads the file
    ((1.0, 0.0), [], True),
    ((0.0, 0.0), [], False),
    ((0, 0), [], False),
    ((1.0, 1.0), ["lora"], False),
])
def test_a_missing_lora_stops_the_run_only_when_it_would_be_read(strengths, off, blocks):
    caps = _with_lora()
    slots, _ = stations.apply_inputs(stations.slots_for("sd15", caps), {
        "prompt": {"text": "x"},
        "module.lora": {"file_1": "gone.safetensors", "strength_1": strengths[0], "text_strength_1": strengths[1],
                        "file_2": "style.safetensors"}})
    next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps({"_off": {"modules": off}})
    answer = stations.plan(slots, caps)
    assert answer["queueable"] is not blocks, answer["incomplete"]
    assert any("gone.safetensors" in r for r in answer["incomplete"]) is blocks
    if not blocks and not off:
        sent = answer["prompt"]["settings"]["lora"]
        assert sent["file_1"] == "" and sent["file_2"] == "e" * 64


def test_a_saved_choice_that_was_removed_runs_as_the_one_that_took_its_place():
    slots = lambda method: [{"id": "module.sla", "module": "sla", "inputs": {"enabled": True, "method": method, "tau": 1.1}}]
    values, problems = stations.module_settings(slots("sol-attn2"), _every_module())
    assert problems == [] and values["sla"]["method"] == "sol-attn" and values["sla"]["tau"] == 1.1


def _streamed(tmp_path, monkeypatch, during_join):
    """A finished streamed run of two parts, with `during_join(runs)` happening while its video is being joined."""
    from core import video_pipe
    monkeypatch.setattr(runs_mod, "POLL", 60)
    session = FakeSession()
    r = runs_mod.Runs(tmp_path, lambda: session, lambda e: None)
    r.close()
    monkeypatch.setattr(r, "_sign", lambda *a: None)
    first = []

    def join_files(files, dest, folder):
        if len(files) == 2 and not first:
            first.append(True)
            during_join(r)
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise video_pipe.ClipError(f"gone: {missing}")
        dest.write_bytes(b"video")

    monkeypatch.setattr(video_pipe, "join_files", join_files)
    r.jobs["j1"] = {"extra": {}, "client": "c", "outputs": None, "seen": {"id": "j1", "state": "running"}}
    return r


DONE = {"id": "j1", "state": "done", "results": {"video_parts": ["a" * 64, "b" * 64]}}


def test_an_older_answer_arriving_late_does_not_take_the_finished_videos_pieces(tmp_path, monkeypatch):
    def late(r):          # Stop's own answer, still saying "running", read on another thread
        def stop():
            r._update("j1", {"id": "j1", "state": "running", "partial": {"n": 1, "parts": ["a" * 64]}})
            thread = r.jobs["j1"].get("live_thread")
            if thread:
                thread.join(0.5)
        other = threading.Thread(target=stop)
        other.start()
        other.join(2)

    r = _streamed(tmp_path, monkeypatch, late)
    r._update("j1", DONE)
    got = r.get("j1")
    assert got["state"] == "done" and got["outputs"]["video"], got["error"]


def test_a_finished_video_is_brought_once_when_two_threads_hear_of_it(tmp_path, monkeypatch):
    joins = []

    def twice(r):
        joins.append(True)
        other = threading.Thread(target=r._update, args=("j1", DONE))
        other.start()
        other.join(1)

    r = _streamed(tmp_path, monkeypatch, twice)
    r._update("j1", DONE)
    got = r.get("j1")
    assert got["state"] == "done" and got["outputs"]["video"] and (tmp_path / "j1-whole.mp4").is_file(), got["error"]
