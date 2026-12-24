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


def test_a_new_generate_forgets_what_nobody_rated():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.capture("fox", "reins", {25: _v(2)}, prompt_id="p2")
    assert store.new_generation() == 2
    out = store.rate("p1", "liked")
    assert out["recorded"] == [] and "new Generate" in out["why"]
    assert store.rate("p2", "liked")["recorded"] == []
    assert not list((store.ROOT / "fox").glob("*.pending.npz"))
    store.capture("fox", "reins", {25: _v(3)}, prompt_id="p3")           # the next Generate's runs still work
    assert store.rate("p3", "liked")["recorded"] == ["reins"]


def test_rated_rows_survive_a_new_generate():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.new_generation()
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


def test_a_cleared_rating_can_be_given_again_while_its_generate_is_the_latest():
    store.capture("fox", "reins", {25: _v(1)}, prompt_id="p1")
    store.rate("p1", "liked")
    store.rate("p1", None)                                  # "I take it back"
    assert store.counts("fox", "reins") == (0, 0)
    out = store.rate("p1", "disliked")
    assert out["recorded"] == ["reins"] and store.counts("fox", "reins") == (0, 1)
    store.rate("p1", None)
    store.new_generation()                                  # the next Generate: nothing waits any more
    out = store.rate("p1", "liked")
    assert out["recorded"] == [] and out["why"]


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
    assert out["recorded"] == [] and "captured nothing" in out["why"]
    assert "new Generate" not in out["why"]          # nothing started since: blaming one would be false


def test_a_clip_that_captured_nothing_is_not_blamed_on_a_later_generate():
    store.capture("k", "vel", {"a": np.zeros(2, np.float32)}, prompt_id="p1")
    store.new_generation()
    store.capture("k", "vel", {"a": np.zeros(2, np.float32)}, prompt_id="p2")   # p2 ran and kept p1's forgetting on record
    first, third = store.rate("p1", "liked"), store.rate("p3", "liked")
    assert "new Generate" in first["why"] and first["reason"] == "forgotten"
    assert "captured nothing" in third["why"] and third["reason"] == "nothing"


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


def test_a_new_generate_spares_the_run_it_already_queued():
    """The 'new Generate' call goes out after its first run is queued; a short run may have captured first."""
    store.capture("k", "vel", {"a": np.zeros(2, np.float32)}, prompt_id="old")
    store.capture("k", "vel", {"a": np.zeros(2, np.float32)}, prompt_id="mine")
    store.new_generation(keep="mine")
    assert store.rate("mine", "liked")["recorded"] == ["vel"]
    assert store.rate("old", "liked")["reason"] == "forgotten"


def test_an_unreadable_waiting_capture_does_not_stop_a_new_generate_forgetting_the_rest():
    store.capture("k", "vel", {"a": np.zeros(2, np.float32)}, prompt_id="old")
    store._pending_path("k", "vel").write_bytes(b"not a tensor file")
    assert store.new_generation(keep="mine") >= 1
    assert not store._pending_path("k", "vel").exists()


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


def test_a_named_key_is_what_every_learner_uses_and_without_one_only_those_with_a_record_per_model_run():
    from client import learning
    from engine.modules.attention_steering.client import automatic_key
    def job(**chosen):
        on = ("attention_steering", "trajectory_guidance")
        return {"model": {"files": {"denoiser": {"sha256": "a" * 64}}}, "inputs": {"prompt": "a fox"}, "plan": [{"module": m} for m in on],
                "settings": {m: {} for m in on}, **({"taste": chosen} if chosen else {})}

    sent, pending, _ = learning.prepare(job(key="fox", freeze=False))
    assert [s["module"] for s in sent["plan"]] == ["attention_steering", "trajectory_guidance"]
    assert pending["key"] == "fox" and "module_keys" not in pending

    sent, pending, notes = learning.prepare(job())
    own = automatic_key(job())
    assert [s["module"] for s in sent["plan"]] == ["attention_steering"] and any("Taste key" in n for n in notes)
    assert pending["key"] is None and pending["module_keys"] == {"attention_steering": own}

    learning.prepare(job(key="", freeze=True))
    assert store.is_frozen(own) and not store.is_frozen("fox"), "Freeze also stops what is learned for the model file"
    learning.prepare(job())
    assert not store.is_frozen(own)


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
