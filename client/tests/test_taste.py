"""Taste keys on the client: capture -> rate pairing, re-rating, and the direction math (v5's cases, numpy)."""

import numpy as np
import pytest

from client import taste as store
from client import taste


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path / "taste")
    return tmp_path / "taste"


def _v(x):
    return np.array([float(x), 0.0], dtype=np.float32)


def test_a_run_is_recorded_once_and_a_re_rating_changes_it_never_adds_a_row():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    assert store.rate("p1", "liked")["recorded"] == ["reins"]
    assert store.counts("fox", "reins") == (1, 0)
    # The pending capture is spent: rating p1 again changes it, never adds a row.
    assert store.rate("p1", "disliked")["updated"] == ["reins"]
    assert store.counts("fox", "reins") == (0, 1)
    store.rate("p1", None)
    assert store.counts("fox", "reins") == (0, 0)


def test_every_run_of_one_generate_waits_for_its_own_rating():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    store.capture("fox", "reins", {25: _v(3)}, prompt_id="p3")
    assert store.rate("p2", "liked")["recorded"] == ["reins"]       # not the latest run, still rateable
    assert store.rate("p1", "disliked")["recorded"] == ["reins"]
    assert store.rate("p3", "liked")["recorded"] == ["reins"]
    assert store.counts("fox", "reins") == (2, 1)
    rows = store.load("fox", "reins")["rows"]
    assert [float(r["rows"]["25"][0]) for r in rows] == [2.0, 1.0, 3.0]    # each row holds ITS run's capture


def test_an_unrated_clip_can_be_rated_after_later_generates_and_a_restart():
    for i in range(1, 6):
        store.capture("fox", "reins", {25: _v(i)}, prompt_id=f"p{i}")
    store._loaded.clear()                                                  # a new process: only what is on disk is there
    assert store.rate("p2", "liked")["recorded"] == ["reins"]
    assert store.rate("p5", "disliked")["recorded"] == ["reins"]
    store.capture("fox", "reins", {25: _v(6)}, prompt_id="p6")
    assert store.rate("p1", "liked")["recorded"] == ["reins"]
    store._loaded.clear()
    rows = {r["prompt_id"]: float(r["rows"]["25"][0]) for r in store.load("fox", "reins")["rows"]}
    assert rows == {"p2": 2.0, "p5": 5.0, "p1": 1.0}                       # each with its own run's capture


def test_what_waits_is_bounded_in_number_and_size_and_the_oldest_go(monkeypatch):
    waiting = lambda: len(list((store.ROOT / "fox").glob("*.pending.npz")))
    monkeypatch.setattr(store, "MAX_PENDING", 3)
    for i in range(6):
        store.capture("fox", "reins", {25: _v(i)}, prompt_id=f"p{i}")
    assert waiting() == 4                                                  # the latest and three before it
    out = store.rate("p0", "liked")
    assert out["recorded"] == [] and "too many newer clips" in out["why"]
    assert store.rate("p2", "liked")["recorded"] == ["reins"]
    monkeypatch.setattr(store, "MAX_PENDING_BYTES", 1)
    store.capture("fox", "reins", {25: _v(7)}, prompt_id="p7")
    assert waiting() == 1 and store.rate("p7", "liked")["recorded"] == ["reins"]
    monkeypatch.setattr(store, "MAX_RUNS", 2)
    store.capture("fox", "reins", {25: _v(8)}, prompt_id="p8")
    assert list(store._read_latest()["runs"]) == ["p7", "p8"]


def test_the_app_learns_from_a_rating_while_no_backend_is_connected(tmp_path):
    import asyncio
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from client import taste_routes

    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")

    store.capture("fox", "h3_reader", {"test": _v(1)}, prompt_id="p1")

    async def go():
        table, app = web.RouteTableDef(), web.Application()
        taste_routes.register(table, "")
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            body = {"prompt_id": "p1", "rating": "liked", "grade": "exceptional"}
            assert (await c.post("/api/m/taste/rate", json=body)).status == 200
            assert store.load("fox", "h3_reader")["rows"][0]["grade"] == "exceptional"
            assert "grade" not in store.load("fox", "reins")["rows"][0]
            assert (await c.post("/api/m/taste/rate", json=dict(body, rating="disliked"))).status == 400
            for rating in ("liked", "liked", "disliked"):
                assert (await c.post("/api/m/taste/rate", json={"prompt_id": "p1", "rating": rating})).status == 200
                store._loaded.clear()
                assert sum(store.counts("fox", "reins")) == 1              # there at once, and once
    asyncio.run(go())
    assert "grade" not in store.load("fox", "h3_reader")["rows"][0]
    assert store.counts("fox", "reins") == (0, 1)


def test_a_rating_can_be_changed_after_newer_clips():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    assert store.counts("fox", "reins") == (1, 0)
    assert store.rate("p1", "disliked")["updated"] == ["reins"]            # changing your mind still works


def test_an_id_that_cannot_name_a_file_is_never_kept_aside_and_never_crashes():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="../evil")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    assert not list(store.ROOT.rglob("*evil*"))
    assert store.rate("../evil", "liked")["recorded"] == []
    assert store.rate("p2", "liked")["recorded"] == ["reins"]


def test_pending_runs_are_not_part_of_an_export_and_clearing_a_kind_forgets_them(tmp_path):
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    store.rate("p2", "liked")
    out = tmp_path / "k.zip"
    store.export_key("fox", out)
    import zipfile
    assert zipfile.ZipFile(out).namelist() == ["reins.npz"]
    store.clear_kind("fox", "reins")
    assert not list((store.ROOT / "fox").glob("reins*"))


def test_every_kind_of_one_run_is_recorded_together():
    store.capture("fox", "reins", {1: _v(1)}, prompt_id="p1")
    store.capture("fox", "dynashift", {1: _v(1)}, prompt_id="p1")
    assert sorted(store.rate("p1", "liked")["recorded"]) == ["dynashift", "reins"]


def test_direction_needs_two_of_each_and_points_liked_minus_disliked():
    for i, (x, r) in enumerate([(3, "liked"), (-3, "disliked"), (5, "liked")]):
        store.capture("fox", "k", {7: _v(x)}, prompt_id=f"p{i}")
        store.rate(f"p{i}", r)
    assert store.direction("fox", "k", 7)[0] is None
    store.capture("fox", "k", {7: _v(-1)}, prompt_id="p9")
    store.rate("p9", "disliked")
    d, liked, disliked = store.direction("fox", "k", 7)
    assert (liked, disliked) == (2, 2)
    assert np.allclose(d, [1.0, 0.0])


def test_recent_ratings_outvote_old_ones():
    rows = [(10, "liked"), (-10, "disliked"), (10, "liked"), (-10, "disliked")]
    rows += [(0, "liked")] * 30 + [(1, "disliked")] * 2
    for i, (x, r) in enumerate(rows):
        store.capture("fox", "k", {0: np.array([float(x), float(i % 2)], dtype=np.float32)}, prompt_id=f"p{i}")
        store.rate(f"p{i}", r)
    d, *_ = store.direction("fox", "k", 0)
    assert d[0] < 0                              # the recent disliked +1 dominates the old +-10


def test_bad_names_are_refused():
    for bad in ("", "../x", "a/b", ".hidden", "x."):
        assert not store.valid(bad)
    with pytest.raises(ValueError):
        store.capture("../x", "k", {0: _v(1)}, prompt_id="p")


def test_a_dislike_can_name_the_axis_and_a_blind_learner_reads_it_as_neutral():
    for i, axis in enumerate([None, "image", "composition"]):
        store.capture("fox", "k", {1: _v(i)}, prompt_id=f"p{i}")
        store.rate(f"p{i}", "disliked", axis)
    rows = store.load("fox", "k")["rows"]
    assert [r.get("axis") for r in rows] == [None, "image", "composition"]
    # composition learners cannot judge a bad PICTURE; the picture learner cannot judge a bad plan
    assert [r["reward"] for r in store.blind(rows, "image")] == [-1.0, 0.0, -1.0]
    assert [r["reward"] for r in store.blind(rows, "composition")] == [-1.0, -1.0, 0.0]
    assert [r["reward"] for r in store.blind(rows, None)] == [-1.0] * 3
    assert rows[1]["reward"] == -1.0                       # the stored rows are never edited


def test_changing_the_rating_drops_or_sets_the_axis_and_bad_axes_are_refused():
    store.capture("fox", "k", {1: _v(1)}, prompt_id="p1")
    store.rate("p1", "disliked", "image")
    store.rate("p1", "liked")
    assert "axis" not in store.load("fox", "k")["rows"][0]
    store.rate("p1", "disliked", "composition")
    assert store.load("fox", "k")["rows"][0]["axis"] == "composition"
    for bad in [("liked", "image"), ("disliked", "colour"), (None, "image")]:
        with pytest.raises(ValueError):
            store.rate("p1", *bad)


def test_the_learners_read_through_the_blind_view():
    for i, axis in enumerate(["image", "composition"]):
        store.capture("fox", "k", {1: _v(i)}, prompt_id=f"p{i}")
        store.rate(f"p{i}", "disliked", axis)
    h = taste.Handle("fox")
    assert [r["reward"] for r in h.rows("k", blind_to="image")] == [0.0, -1.0]
    assert [r["reward"] for r in h.rows("k")] == [-1.0, -1.0]


def test_a_cleared_rating_can_be_given_again():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.rate("p1", None)                                  # "I take it back"
    assert store.counts("fox", "reins") == (0, 0)
    out = store.rate("p1", "disliked")
    assert out["recorded"] == ["reins"] and store.counts("fox", "reins") == (0, 1)
    store.rate("p1", None)
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    assert store.rate("p1", "liked")["recorded"] == ["reins"] and store.counts("fox", "reins") == (1, 0)


def test_a_cleared_rating_beside_a_newer_run_goes_aside_not_over_it():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    store.rate("p1", None)
    assert store.rate("p2", "liked")["recorded"] == ["reins"]
    assert store.rate("p1", "disliked")["recorded"] == ["reins"]
    rows = {r["prompt_id"]: float(r["rows"]["25"][0]) for r in store.load("fox", "reins")["rows"]}
    assert rows == {"p2": 2.0, "p1": 1.0}


def test_a_rating_says_why_when_nothing_was_kept_for_the_clip():
    out = store.rate("never-captured", "liked")
    assert out["recorded"] == [] and "no learning feature acted on it" in out["why"]


def test_deleting_a_key_leaves_other_keys_runs_ratable_and_one_run_can_wait_under_two_keys():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.capture("wolf", "reins", {25: _v(2)}, prompt_id="p1")        # one run, two keys
    store.capture("wolf", "reins", {25: _v(3)}, prompt_id="p2")
    store.delete("fox")
    assert sorted(store.rate("p1", "liked")["recorded"]) == ["reins"]
    assert store.counts("wolf", "reins") == (1, 0) and store.counts("fox", "reins") == (0, 0)
    assert store.rate("p2", "liked")["recorded"] == ["reins"]


def test_a_run_waiting_under_two_keys_teaches_both():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.capture("wolf", "reins", {25: _v(2)}, prompt_id="p1")
    assert store.rate("p1", "liked")["recorded"] == ["reins", "reins"]
    assert store.counts("fox", "reins") == (1, 0) and store.counts("wolf", "reins") == (1, 0)


def test_a_liked_only_kind_banks_likes_and_never_lets_dislikes_push_them_out():
    for i in range(3):
        store.capture("fox", "vel", {"v": _v(i)}, prompt_id=f"l{i}", keep=4, only="liked")
        assert store.rate(f"l{i}", "liked")["recorded"] == ["vel"]
    for i in range(10):
        store.capture("fox", "vel", {"v": _v(9)}, prompt_id=f"d{i}", keep=4, only="liked")
        out = store.rate(f"d{i}", "disliked")
        assert out["recorded"] == [] and out["skipped"] == ["vel"] and out["why"] is None
    assert store.counts("fox", "vel") == (3, 0)


def test_a_changed_mind_on_a_liked_only_clip_works_both_ways():
    store.capture("fox", "vel", {"v": _v(1)}, prompt_id="p", only="liked")
    store.rate("p", "disliked")
    assert store.rate("p", "liked")["recorded"] == ["vel"]
    assert store.counts("fox", "vel") == (1, 0)
    store.rate("p", "disliked")                       # liked -> disliked leaves no row behind
    assert store.counts("fox", "vel") == (0, 0)
    assert store.rate("p", "liked")["recorded"] == ["vel"]


def test_a_like_after_a_dislike_also_records_the_liked_only_capture():
    store.capture("fox", "vel", {"v": _v(1)}, prompt_id="p", only="liked")
    store.capture("fox", "reins", {"v": _v(1)}, prompt_id="p")
    store.rate("p", "disliked")
    out = store.rate("p", "liked")
    assert out["updated"] == ["reins"] and out["recorded"] == ["vel"] and out["why"] is None
    assert store.counts("fox", "vel") == store.counts("fox", "reins") == (1, 0)


@pytest.mark.parametrize("damage", ["garbage", "truncated", "empty"])
def test_a_damaged_file_is_set_aside_and_stops_nothing_else(damage):
    for key in ("bear", "fox"):
        store.capture(key, "reins", {"v": _v(1)}, prompt_id=key)
        store.rate(key, "liked")
    path = store.kind_path("bear", "reins")
    good = path.read_bytes()
    bad = {"garbage": b"not a rating file", "truncated": good[:len(good)//2], "empty": b""}[damage]
    path.write_bytes(bad)
    assert store.rate("fox", "disliked")["updated"] == ["reins"]
    assert store.counts("fox", "reins") == (0, 1) and store.counts("bear", "reins") == (0, 0)
    assert path.with_name("reins.npz.bad").read_bytes() == bad
    # The key goes on learning, and a second damaged file does not replace the first copy.
    store.capture("bear", "reins", {"v": _v(1)}, prompt_id="next")
    store._pending_path("bear", "reins").write_bytes(bad)
    store.capture("bear", "reins", {"v": _v(1)}, prompt_id="later")
    assert store.rate("later", "liked")["recorded"] == ["reins"]
    path.write_bytes(b"again")
    assert store.load("bear", "reins")["rows"] == []
    assert path.with_name("reins.npz.bad2").read_bytes() == b"again"


def test_a_kind_of_mixed_sizes_exports_and_imports(tmp_path):
    store.capture("fox", "vel", {"v": np.ones((2, 2), np.float32)}, prompt_id="a", mixed=True)
    store.rate("a", "liked")
    store.capture("fox", "vel", {"v": np.ones((3, 3), np.float32)}, prompt_id="b", mixed=True)
    store.rate("b", "liked")
    out = tmp_path / "k.zip"
    store.export_key("fox", out)
    assert store.import_key("wolf", out) == 1
    assert store.counts("wolf", "vel") == (2, 0)
    # a kind that did not say so still must hold one shape per name
    store.capture("bear", "reins", {"v": np.ones((2, 2), np.float32)}, prompt_id="c")
    store.rate("c", "liked")
    store.capture("bear", "reins", {"v": np.ones((3, 3), np.float32)}, prompt_id="d")
    store.rate("d", "liked")
    store.export_key("bear", tmp_path / "b.zip")
    with pytest.raises(ValueError):
        store.import_key("cub", tmp_path / "b.zip")


def test_a_frozen_key_keeps_what_it_learned_and_ignores_new_ratings():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    store.set_frozen("fox", True)
    out = store.rate("p2", "disliked")
    assert out["recorded"] == [] and out["frozen"] == ["fox"] and "frozen" in out["why"]
    assert store.counts("fox", "reins") == (1, 0)                   # the new rating taught nothing
    assert store.rate("p1", "disliked")["updated"] == []            # nor did a changed mind about an old one
    assert store.counts("fox", "reins") == (1, 0)
    store.set_frozen("fox", False)                                  # thawed: the waiting capture can be rated again
    assert store.rate("p2", "disliked")["recorded"] == ["reins"]
    assert store.counts("fox", "reins") == (1, 1)


def test_taking_a_rating_back_from_a_frozen_key_says_it_changes_nothing():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.set_frozen("fox", True)
    out = store.rate("p1", None)
    assert out["frozen"] == ["fox"] and "frozen" in out["why"]
    assert store.counts("fox", "reins") == (1, 0)


def test_a_clip_no_key_remembers_teaches_nothing_while_every_key_is_frozen():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    assert "frozen" not in store.rate("ghost", "liked")             # an unfrozen key may still be the clip's own: it is heard
    store.set_frozen("fox", True)
    out = store.rate("ghost", "liked")
    assert out["frozen"] == ["fox"] and not out["recorded"] and not out["updated"]
    assert store.rate("ghost", None)["frozen"] == ["fox"]


def test_a_frozen_key_draws_its_best_known_values():
    store.set_frozen("fox", True)
    rng = taste.Handle("fox").rng()
    assert rng.betavariate(3, 1) == 0.75 and rng.gauss(2.0, 5.0) == 2.0 and rng.random() == 1.0
    store.set_frozen("fox", False)
    import random
    assert taste.Handle("fox").rng() is random


def test_a_key_file_with_pickled_objects_is_refused(tmp_path):
    import zipfile
    bad = tmp_path / "bad.npz"
    np.savez(bad, meta=np.array([{"x": 1}], dtype=object))
    with zipfile.ZipFile(tmp_path / "k.zip", "w") as zf:
        zf.write(bad, "reins.npz")
    with pytest.raises(ValueError):
        store.import_key("evil", tmp_path / "k.zip")


def test_replacing_a_frozen_key_leaves_it_frozen(tmp_path):
    store.capture("fox", "reins", {"v": _v(1)}, prompt_id="p")
    store.rate("p", "liked")
    store.export_key("fox", tmp_path / "fox.zip")
    store.set_frozen("fox", True)
    store.import_key("fox", tmp_path / "fox.zip", overwrite=True)
    assert store.is_frozen("fox") and store.counts("fox", "reins") == (1, 0)


def test_every_learner_uses_the_typed_key_or_the_default_one():
    from client import learning
    def job(**chosen):
        on = ("attention_steering", "ideas", "trajectory_guidance", "shot_memory")
        return {"model": {"files": {"denoiser": {"sha256": "a" * 64}}}, "inputs": {"prompt": "a fox"}, "plan": [{"module": m} for m in on],
                "settings": {m: {} for m in on}, **({"taste": chosen} if chosen else {})}

    for chosen, key in ((dict(key="fox", freeze=False), "fox"), ({}, "default")):
        sent, pending, notes = learning.prepare(job(**chosen))
        assert len(sent["plan"]) == 4 and pending["key"] == key and not any("set a Taste key" in n for n in notes)
        assert store.keys() == sorted({"fox", key}), "no key is made that nobody typed, but the default one"

    learning.prepare(job(key="", freeze=True))
    assert store.is_frozen("default") and not store.is_frozen("fox")
    learning.prepare(job())
    assert not store.is_frozen("default")


def test_the_list_of_waiting_runs_is_written_whole(tmp_path, monkeypatch):
    from client import taste
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    taste._write_latest({"runs": {"a": {}}})

    def cut(path, text, *a, **k):
        with open(path, "w") as f:
            f.write(text[:3])
        raise OSError("no space left on device")
    monkeypatch.setattr(type(tmp_path), "write_text", cut)
    with pytest.raises(OSError):
        taste._write_latest({"runs": {"b": {}}})
    assert taste._read_latest() == {"runs": {"a": {}}}


def _old_clip(i, ideas=True):
    """What Attention steering kept beside a clip while Ideas was a part of it."""
    row = {"focus": np.array([.03, .03], np.float32), "cond": np.full(4, i, np.float16), "terms_v1": np.arange(256, dtype=np.uint64)}
    if ideas:
        drawn = np.zeros((24, 2), np.int64)
        drawn[0] = 7, 1
        row.update(said_v1=np.arange(48, dtype=np.int64), ideas_v2=drawn, terms_k1=np.zeros(64, np.int64), scores_k1=np.zeros(64, np.float32))
    return row


def test_what_ideas_learned_moves_out_of_attention_steering(tmp_path):
    import json
    for i in range(3):
        store.capture("fox", "attention_steering", _old_clip(i, i < 2), prompt_id=f"p{i}")
        store.rate(f"p{i}", "disliked", faults={"adherence": "missing"}, marks={"words": "kite"})
        if i == 0:                                                # already split by the rating: put it back the old way
            assert store.counts("fox", "ideas") == (0, 1)
    rows = store.load("fox", "ideas")["rows"]
    assert [r["prompt_id"] for r in rows] == ["p0", "p1"] and all(r["marks"]["words"] and r["keep"] == store.IDEA_ROWS for r in rows)
    assert set(rows[0]["rows"]) == {"said_v1", "ideas_v2", "cond", "terms_v1", "terms_k1", "scores_k1"}
    left = store.load("fox", "attention_steering")["rows"]
    assert len(left) == 3 and set(left[0]["rows"]) == {"focus", "cond", "terms_v1", "terms_k1", "scores_k1", "ideas_had_v1"} and "ideas_had_v1" not in left[2]["rows"]
    assert store.split_ideas("fox") == 0

    folder = store._dir("fox")
    (folder / "attention_steering.phrases.json").write_text(json.dumps([["scene", "a kite"]]))
    store.bring_up_to_date()
    assert json.loads((folder / "ideas.phrases.json").read_text()) == [["scene", "a kite"]]
    store.rate("p1", "liked")
    assert store.counts("fox", "ideas") == (1, 1) and store.counts("fox", "attention_steering") == (1, 2)
    store.clear_kind("fox", "ideas")
    store.bring_up_to_date()
    assert [k["kind"] for k in store.key_kinds("fox")] == ["attention_steering"], "deleted ideas do not come back"


def test_records_of_single_model_files_join_the_default_key(tmp_path):
    import json
    old, other = "H3-focus-" + "a" * 20, "H3-focus-" + "b" * 20
    for key, names in ((old, ("p0", "p1")), (other, ("p2",)), ("default", ("p3",)), ("fox", ("p4",))):
        for name in names:
            store.capture(key, "attention_steering", _old_clip(1), prompt_id=name)
            store.capture(key, "shot_memory", {"grid": np.zeros(3, np.float32)}, prompt_id=name)
            store.rate(name, "liked")
        (store._dir(key) / "ideas.phrases.json").write_text(json.dumps([["scene", "a kite"], ["scene", f"a {key[-1]}"]]))
        (store._dir(key) / "ideas.order.json").write_text(json.dumps([[1, 2, 1]]))
    store.capture(old, "attention_steering", _old_clip(5), prompt_id="waits")
    store.bring_up_to_date()
    store.bring_up_to_date()
    assert store.keys() == ["default", "fox"]
    for kind in ("attention_steering", "ideas", "shot_memory"):
        ids = [r["prompt_id"] for r in store.load("default", kind)["rows"]]
        assert sorted(ids) == ["p0", "p1", "p2", "p3"] and ids[-1] == "p3", kind
    assert [p for _, p in json.loads((store._dir("default") / "ideas.phrases.json").read_text())][-2:] == ["a kite", "a t"]
    assert json.loads((store._dir("default") / "ideas.order.json").read_text()) == [[1, 2, 1]]
    assert store.rate("waits", "liked")["recorded"] == ["attention_steering"], "a clip made before the move can still be rated"
    assert "waits" in [r["prompt_id"] for r in store.load("default", "ideas")["rows"]]


def test_a_record_that_cannot_be_moved_stays(tmp_path, monkeypatch):
    old = "H3-focus-" + "a" * 20
    store.capture(old, "attention_steering", _old_clip(1, False), prompt_id="p")
    store.rate("p", "liked")
    def full(*_):
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(store, "_write", full)
        assert store.join_model_records() == 0
    assert store.counts(old, "attention_steering") == (1, 0)
    assert store.join_model_records() == 1 and store.counts("default", "attention_steering") == (1, 0)


def test_a_delete_takes_every_file_of_the_feature_and_no_other(tmp_path):
    folder = store._dir("fox")
    folder.mkdir(parents=True)
    for name in ("ideas.npz", "ideas.npz.bad", "ideas.phrases.json", "ideas.scenes.json", "ideas.p1.pending.npz", "ideas_two.npz", "shot_memory.npz"):
        (folder / name).write_bytes(b"x")
    assert {k["kind"]: k["bytes"] for k in store.key_kinds("fox") if k["kind"] != "ideas"} == {"ideas_two": 1, "shot_memory": 1}
    store.clear_kind("fox", "ideas")
    assert sorted(p.name for p in folder.iterdir()) == ["ideas_two.npz", "shot_memory.npz"]


def test_export_reader_with_variable_word_counts(tmp_path):
    for i in (2, 5):
        store.capture("fox", "attention_steering", {"concept_keys_v1": np.arange(i),
                      "concept_deltas_v1": np.zeros((i, 3))}, prompt_id=f"p{i}")
        store.capture("fox", "h3_reader", {"reader_trial_v1": np.zeros((8, 8))}, prompt_id=f"p{i}")
        store.rate(f"p{i}", "liked", grade="great")
    path = tmp_path / "export.zip"
    store.export_key("fox", path)
    store.import_key("copy", path)
    assert store.counts("copy", "attention_steering") == (2, 0)
    assert [r["grade"] for r in store.load("copy", "h3_reader")["rows"]] == ["great", "great"]
