"""Composer > Files: every cache is listed with its size, and its Delete removes it and nothing else."""
import asyncio
import json
import types

import pytest

pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from client import learning, taste, web  # noqa: E402
from core import config, jobs, projects  # noqa: E402


@pytest.fixture
def made(tmp_path, monkeypatch):
    """An app with something in every cache and in the folders beside them."""
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(config, "TRAINING_DIR", tmp_path / "training")
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "log.jsonl")
    monkeypatch.setattr(taste, "ROOT", taste.ROOT)
    monkeypatch.setattr(config, "LOCAL_DIRS", {})
    state = tmp_path / "state"
    backend = web.Backend(state, state / "i.json", finder=lambda *a, **k: types.SimpleNamespace(session=None, how="", tried=[]))
    backend.search = backend.look_here = lambda: None
    app = web.build_app(backend, tmp_path / "results")
    cached = {"generated": state / "temp" / "funui_upscaled" / "a.mp4", "prepared": tmp_path / "prepared" / "a.mp4", "thumbnails": tmp_path / "media" / "thumbnails" / "a.jpg",
              "fingerprints": state / "media-hashes.json", "prompts": state / "taste-prompts" / "a.npy", "block_map": state / "block_map" / "36_blocks.json",
              "phrase_probe": state / "phrase_probe.latest.json", "taggers": tmp_path / "training" / "taggers" / "SmilingWolf__wd-vit-tagger-v3" / "model.onnx", "log": tmp_path / "log.jsonl"}
    own = [tmp_path / "media" / "mine.png", tmp_path / "results" / "kept.mp4", tmp_path / "training" / "sets" / "s.json", state / "taste" / "fox" / "ideas.npz", state / "known_hosts", state / "block_map.enabled"]
    for path in [*cached.values(), *own]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("0123456789")
    return app, cached, own


def ask(app, *calls):
    async def go():
        out = []
        async with TestClient(TestServer(app)) as tc:
            for method, path in calls:
                answer = await tc.request(method, "/fun/api/caches" + path)
                out.append((answer.status, await answer.json()))
        return out
    return asyncio.run(go())


def test_each_cache_is_listed_and_its_delete_removes_only_its_own_files(made):
    app, cached, own = made
    (_, first), *rest = ask(app, ("GET", ""), *(("DELETE", f"/{name}") for name in cached))
    assert {r["id"]: r["size"] for r in first["caches"]} == {name: 10 for name in cached}
    left = set(cached)
    for name, (status, body) in zip(cached, rest):
        left.discard(name)
        assert status == 200 and {r["id"] for r in body["caches"]} == left, name
    assert all(path.read_text() == "0123456789" for path in own)


def test_an_unknown_cache_is_refused(made):
    assert ask(made[0], ("DELETE", "/results"))[0][0] == 404


def test_generated_files_stay_while_something_is_being_made(made, monkeypatch):
    app, cached, _own = made
    monkeypatch.setattr(jobs, "busy", lambda: 1)
    status, body = ask(app, ("DELETE", "/generated"))[0]
    assert status == 409 and "being made" in body["why"] and cached["generated"].is_file()


@pytest.mark.parametrize("delete", [lambda: taste.clear_kind("fox", "ideas"), lambda: taste.delete("fox")])
def test_deleting_what_was_learned_takes_the_encoded_prompts_too(tmp_path, monkeypatch, delete):
    import numpy as np
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    learning.remember_cond("a red kite", np.ones(4, dtype=np.float32))
    assert learning.known_cond("a red kite") is not None
    delete()
    assert learning.known_cond("a red kite") is None and not list(tmp_path.glob("taste-prompts/*"))


def temp_with(tmp_path, *names):
    temp = tmp_path / "state" / "temp"
    for name in names:
        (temp / name).parent.mkdir(parents=True, exist_ok=True)
        (temp / name).write_text("0123456789")
    return temp


def left(temp):
    return sorted(p.relative_to(temp).as_posix() for p in temp.rglob("*"))


def project_file(tmp_path, name, doc):
    folder = tmp_path / "projects"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(doc if isinstance(doc, str) else json.dumps(doc))


def clip(name, sub=""):
    return {"id": name, "start_sec": 0, "dur_sec": 1, "media": {"filename": name, "subfolder": sub, "type": "temp"}}


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Start the app on the folders of `tmp_path`, as a restart does."""
    for name, folder in (("PROJECTS_DIR", "projects"), ("MEDIA_DIR", "media"), ("TRAINING_DIR", "training")):
        monkeypatch.setattr(config, name, tmp_path / folder)
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "log.jsonl")
    monkeypatch.setattr(config, "LOCAL_DIRS", {})
    monkeypatch.setattr(taste, "ROOT", taste.ROOT)

    def go():
        state = tmp_path / "state"
        backend = web.Backend(state, state / "i.json", finder=lambda *a, **k: types.SimpleNamespace(session=None, how="", tried=[]))
        backend.search = backend.look_here = lambda: None
        return web.build_app(backend, tmp_path / "results")
    return go


def test_a_restart_keeps_the_videos_on_every_projects_timeline_and_clears_the_rest(tmp_path, start):
    temp = temp_with(tmp_path, "a.mp4", "take.mp4", "b.mp4", "old.mp4", "funui_upscaled/c.mp4", "funui_upscaled/take2.mp4", "a.mp4.part", "funui_interpolated/d.mp4", "funui_preview.mp4")
    (temp / "funui_raw_c.json").write_text(json.dumps({"filename": "b.mp4", "subfolder": "", "type": "temp"}))         # c was upscaled from b
    (temp / "funui_parts_a.json").write_text("[]")
    project_file(tmp_path, "0000000000a1", {"scenes": [{"id": "s"}], "video_clips": [clip("a.mp4"), dict(clip("c.mp4", "funui_upscaled"), excluded=True)],
                                   "scene_renders": {"s": {"media": {"filename": "take.mp4", "subfolder": "", "type": "temp"}}}})
    project_file(tmp_path, "0000000000a2", {"scenes": [{"id": "s", "text": "from before videos had a row"}], "scene_renders": {"s": {"media": {"filename": "old.mp4", "subfolder": "", "type": "temp"}}}})
    start()
    assert left(temp) == ["a.mp4", "b.mp4", "funui_parts_a.json", "funui_raw_c.json", "funui_upscaled", "funui_upscaled/c.mp4", "old.mp4"]
    (tmp_path / "projects" / "0000000000a1.json").unlink()                       # its project is deleted: its videos go at the next start
    start()
    assert left(temp) == ["old.mp4"]


def test_a_damaged_project_keeps_every_file_it_names(tmp_path, start):
    temp = temp_with(tmp_path, "a.mp4", "b.mp4", "c.mp4")
    project_file(tmp_path, "0000000000a1", json.dumps({"video_clips": [clip("a.mp4"), clip("b.mp4")]})[:-3])
    project_file(tmp_path, "0000000000a2", {"video_clips": ["x", {"media": 4}, {"media": {"filename": ["c.mp4"], "type": "temp"}}, {"media": {"filename": "c.mp4", "subfolder": 5, "type": "output"}}]})
    start()
    assert left(temp) == ["a.mp4", "b.mp4"]


def test_a_project_that_cannot_be_read_stops_the_clearing(tmp_path, start, monkeypatch):
    temp = temp_with(tmp_path, "a.mp4")

    def refused():
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(projects, "timeline_files", refused)
    app = start()
    assert left(temp) == ["a.mp4"]
    (_, listed), (status, body) = ask(app, ("GET", ""), ("DELETE", "/generated"))
    assert "generated" not in {r["id"] for r in listed["caches"]}
    assert status == 409 and "nothing was deleted" in body["why"] and left(temp) == ["a.mp4"]


def test_delete_generated_files_leaves_the_timelines(tmp_path, start):
    app = start()
    temp = temp_with(tmp_path, "a.mp4", "take.mp4")
    project_file(tmp_path, "0000000000a1", {"video_clips": [clip("a.mp4")]})
    (_, listed), (status, body) = ask(app, ("GET", ""), ("DELETE", "/generated"))
    assert next(r for r in listed["caches"] if r["id"] == "generated")["files"] == 1
    assert status == 200 and "generated" not in {r["id"] for r in body["caches"]} and left(temp) == ["a.mp4"]
