"""Composer > Files: every cache is listed with its size, and its Delete removes it and nothing else."""
import asyncio
import types

import pytest

pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from client import learning, taste, web  # noqa: E402
from core import config, jobs  # noqa: E402


@pytest.fixture
def made(tmp_path, monkeypatch):
    """An app with something in every cache and in the folders beside them."""
    monkeypatch.setattr(config, "MEDIA_DIR", tmp_path / "media")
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
