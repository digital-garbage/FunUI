"""The automatic tagger, run on a tiny ONNX model built here (no download), and the download path with a fake fetch."""

import time

import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from client.training import taggers


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    from core import config
    monkeypatch.setattr(config, "TRAINING_DIR", tmp_path / "training")
    taggers._sessions.clear()
    taggers._state.clear()


def make_tagger(tid="me/tiny"):
    """Input (1,16,16,3), four outputs: tag 0 and 3 are always sure, tag 1 never, tag 2 is a rating."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    w = numpy_helper.from_array(np.zeros((16 * 16 * 3, 4), dtype=np.float32), "w")
    b = numpy_helper.from_array(np.array([9, -9, 9, 9], dtype=np.float32), "b")
    graph = helper.make_graph(
        [helper.make_node("Flatten", ["input"], ["flat"], axis=1), helper.make_node("MatMul", ["flat", "w"], ["m"]),
         helper.make_node("Add", ["m", "b"], ["a"]), helper.make_node("Sigmoid", ["a"], ["out"])],
        "tiny", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 16, 16, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    d = taggers.folder(tid)
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(model.SerializeToString())
    (d / "selected_tags.csv").write_text("tag_id,name,category,count\n1,red_square,0,1\n2,never,0,1\n3,rating_general,9,1\n4,some_name,4,1\n", encoding="utf-8")
    return tid


def test_tags_come_out_by_threshold_and_ratings_never_do():
    from PIL import Image
    tid = make_tagger()
    assert taggers.ready(tid)
    assert taggers.run(tid, Image.new("RGB", (40, 20))) == ["red square"]
    assert taggers.run(tid, Image.new("RGB", (40, 20)), characters=True, character=0.5) == ["red square", "some name"]
    assert taggers.run(tid, Image.new("RGB", (40, 20)), blocked=["Red Square"]) == []


def test_a_job_hands_results_over_per_item():
    from PIL import Image
    tid = make_tagger()
    assert taggers.autotag(tid, [("a", "a.png"), ("b", "missing.png")], {}, lambda p: Image.new("RGB", (8, 8)), "cats", "replace") is True
    for _ in range(100):
        if taggers.job["state"] != "running":
            break
        time.sleep(0.05)
    assert taggers.job["state"] == "done" and taggers.job["results"]["a"] == ["red square"]
    assert (taggers.job["set"], taggers.job["mode"], taggers.job["taken"]) == ("cats", "replace", False)


def test_an_item_that_cannot_be_read_is_called_by_its_own_name():
    from core import config
    tid = make_tagger()

    def load(path):
        raise OSError(f"cannot identify image file '{path}'")
    path = config.TRAINING_DIR / "c4a4c3a576c8.png"
    assert taggers.autotag(tid, [("a", path, "pic1.png")], {}, load)
    for _ in range(100):
        if taggers.job["state"] != "running":
            break
        time.sleep(0.05)
    assert taggers.job["problems"] == ["pic1.png: cannot identify image file 'c4a4c3a576c8.png'"]


def test_a_mistyped_tagger_can_be_taken_off_the_list():
    def fetch(url, dest, progress):
        raise OSError("404")
    assert taggers.download("someone/wd-typo", fetch=fetch)
    for _ in range(100):
        row = [r for r in taggers.listing() if r["id"] == "someone/wd-typo"]
        if row and row[0]["state"] != "downloading":
            break
        time.sleep(0.05)
    assert row[0]["custom"] is True
    assert taggers.remove("someone/wd-typo")
    assert not [r for r in taggers.listing() if r["id"] == "someone/wd-typo"]


def test_an_unknown_name_is_not_a_tagger_and_one_that_is_not_downloaded_says_so():
    assert taggers.spec_of("../etc") is None and taggers.spec_of("a/b")["repo"] == "a/b"
    with pytest.raises(ValueError, match="not downloaded"):
        taggers.session("wd_vit_v3")


def test_download_goes_through_part_files(monkeypatch):
    def fetch(url, dest, progress):
        dest.write_bytes(b"data")
    assert taggers.download("wd_vit_v3", fetch=fetch) is True
    for _ in range(100):
        if taggers.ready("wd_vit_v3"):
            break
        time.sleep(0.05)
    assert taggers.ready("wd_vit_v3") and not list(taggers.folder("wd_vit_v3").glob("*.part"))
    assert taggers.remove("wd_vit_v3") and not taggers.ready("wd_vit_v3")


def test_the_first_download_brings_the_package_that_runs_taggers(monkeypatch):
    here, asked, fetched = [], [], []
    monkeypatch.setattr(taggers, "_runs_here", lambda: bool(here))

    def install(lines):
        asked.extend(lines)
        here.append(1)
        return {"ok": True}
    monkeypatch.setattr(taggers.update, "install_lines", install)

    def fetch(url, dest, progress):
        fetched.append(url)
        dest.write_bytes(b"data")
    assert taggers.download("wd_vit_v3", fetch=fetch)
    for _ in range(100):
        if taggers.ready("wd_vit_v3"):
            break
        time.sleep(0.05)
    assert taggers.ready("wd_vit_v3") and len(asked) == 1 and asked[0].startswith("onnxruntime") and len(fetched) == 2


def test_a_stopped_job_keeps_its_tags_and_never_writes_into_the_next(monkeypatch):
    import threading
    monkeypatch.setattr(taggers, "session", lambda _t: None)
    monkeypatch.setattr(taggers, "run", lambda _t, picture, **_o: [picture])
    reached, go = threading.Event(), threading.Event()

    def load(path):
        if path == "slow":
            reached.set()
            assert go.wait(5)
        return path
    assert taggers.autotag("x", [("a", "one"), ("b", "slow"), ("c", "three")], {}, load, "cats")
    assert reached.wait(5)
    taggers.cancel()
    assert taggers.job["state"] == "cancelled" and taggers.job["results"] == {"a": ["one"]} and not taggers.job["taken"]
    old = [t for t in threading.enumerate() if t.name == "funui-autotag"]
    assert taggers.autotag("x", [("d", "four")], {}, lambda p: p, "dogs")
    go.set()
    for t in old + [t for t in threading.enumerate() if t.name == "funui-autotag"]:
        t.join(5)
    assert taggers.job["state"] == "done" and taggers.job["results"] == {"d": ["four"]} and taggers.job["done"] == 1
