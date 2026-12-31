"""Training sets, captions, rated results and the run record. No ComfyUI needed."""

import pytest

from client.training import captions, media_io, rated, store


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    from core import config
    monkeypatch.setattr(config, "TRAINING_DIR", tmp_path / "training")


def out(name, **extra):
    return {"src": {"kind": "output", "type": "output", "subfolder": "", "filename": name}, **extra}


def test_tags_are_trimmed_and_unique():
    assert captions.split_tags(" a,B ,, a\nc ") == ["a", "B", "c"]
    assert captions.with_parts("red, tall", "zq", "end") == "zq, red, tall, end"
    assert captions.with_parts("red", "", "") == "red" and captions.with_parts("", "zq", "") == "zq"
    assert captions.with_parts("A fox runs.\nIt jumps, twice.", " zq ", None) == "zq, A fox runs.\nIt jumps, twice."


def test_bulk_edits_only_the_chosen_items():
    items = [{"id": "x", "caption": "cat, dog"}, {"id": "y", "caption": "cat"}]
    assert captions.bulk(items, "remove", "cat", ids={"x"}) == 1
    assert items[0]["caption"] == "dog" and items[1]["caption"] == "cat"
    assert captions.bulk(items, "replace", "cat", "lion") == 1 and items[1]["caption"] == "lion"
    assert captions.bulk(items, "add", "") == 0


def test_frequency_counts_each_caption_once():
    assert captions.frequency(["a, b", "a, a", "c"]) == [("a", 2), ("b", 1), ("c", 1)]


def test_a_set_keeps_items_and_drops_what_cannot_be_resolved():
    store.create("one")
    doc, added = store.add("one", [out("a.png"), out("a.png"), out("../x.png"), {"src": {"kind": "output", "type": "output", "subfolder": "../..", "filename": "b.png"}},
                                   {"src": {"kind": "bin", "id": "not an id"}}, out("c.mp4", label="liked")])
    assert added == 2 and [i["media_kind"] for i in doc["items"]] == ["image", "video"] and doc["items"][1]["label"] == "liked"
    with pytest.raises(ValueError):
        store.create("one")


def test_resolve_stays_inside_its_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.png").write_bytes(b"x")
    ok = {"kind": "output", "type": "output", "subfolder": "sub", "filename": "a.png"}
    assert store.resolve(ok, {"output": tmp_path}, lambda i: None) == (tmp_path / "sub" / "a.png").resolve()
    assert store.resolve({**ok, "filename": "gone.png"}, {"output": tmp_path}, lambda i: None) is None
    assert store.resolve({**ok, "type": "temp"}, {"output": tmp_path}, lambda i: None) is None


@pytest.mark.parametrize("rating,label", [("10", "liked"), ("Great", "liked"), ("Exceptional", "liked"), ("1", "disliked"), ("Disliked: bad image", "bad_image"),
                                          ("Disliked: bad composition", "bad_composition"), ("-Just forget it-", None), ("", None)])
def test_ratings_become_labels(rating, label):
    assert rated.label_of(rating) == label


def test_rated_results_come_from_renders_and_earlier_takes_once_each():
    media = lambda n: {"filename": n, "subfolder": "", "type": "output"}
    doc = {"id": "p1", "name": "P", "scenes": [{"id": "s", "rating": "10", "rated": {"text": "a fox"}}],
           "scene_renders": {"s": {"media": media("a.mp4")}},
           "scene_variants": {"s": [{"media": media("a.mp4"), "rating": "10"}, {"media": media("b.mp4"), "rating": "Disliked: bad image"}, {"media": media("c.txt"), "rating": "10"}]}}
    found = rated.scan([doc])
    assert [(r["media"]["filename"], r["label"]) for r in found] == [("a.mp4", "liked"), ("b.mp4", "bad_image")]
    assert found[0]["caption"] == "a fox"


def test_a_clip_and_its_upscaled_copy_are_learned_from_once():
    own, large = {"filename": "a.mp4"}, {"filename": "a_2x.mp4", "subfolder": "funui_upscaled"}
    take = lambda media, run="r1", rating="10": {"media": media, "promptId": run, "rating": rating}
    names = lambda takes: [r["media"]["filename"] for r in rated.once(rated.scan([{"id": "p", "scene_variants": {"s": takes}}]))]
    assert names([take(large), take(own)]) == ["a.mp4"]
    assert names([take({"filename": "b.mp4", "steps": ["upscale"]}), take(own)]) == ["a.mp4"]
    assert names([take(large)]) == ["a_2x.mp4"]                                  # its own video is gone: this one is what is left
    assert names([take(large, rating="1"), take(own)]) == ["a_2x.mp4", "a.mp4"]   # rated apart: two opinions
    assert names([take(large, run="r2"), take(own)]) == ["a_2x.mp4", "a.mp4"]
    assert names([take(large, run=None), take(own, run=None)]) == ["a_2x.mp4", "a.mp4"]


def test_a_rated_prompt_becomes_a_caption_from_the_parts_asked_for():
    from core import shortcuts
    doc = {"anchor": "cinematic", "postfix": "35mm", "postfix_enabled": True, "variables": [{"name": "hero", "value": "Ann"}]}
    items = [shortcuts.Shortcut("fox", ["fox"], ["red fox"]), shortcuts.Shortcut("Ann", ["Ann"], ["tall Ann"])]
    expand = lambda t, variables=None: shortcuts.expand(t, shortcuts=items, seed=1, variables=variables)
    ask = lambda *include: rated.prompt_caption("  a fox\n runs $hero  home ", doc, include, expand)
    assert ask("main") == "a red fox runs $hero home", "variables stay as written unless asked for"
    assert ask("main", "variables") == "a red fox runs tall Ann home"
    assert ask("prefix", "main", "postfix", "variables") == "cinematic a red fox runs tall Ann home 35mm"
    assert ask() == ""
    assert rated.prompt_caption("x", {**doc, "postfix_enabled": False}, ("main", "postfix")) == "x"
    media = {"filename": "a.mp4", "subfolder": "", "type": "output"}
    project = {"id": "p", "anchor": "A", "scenes": [{"id": "s", "rating": "10", "rated": {"text": "a $hero fox"}}], "scene_renders": {"s": {"media": media}}}
    assert rated.scan([project], expand, ("prefix", "main"))[0]["caption"] == "A a $hero red fox"


def _clip(path, frames, fps=24):
    import av
    import numpy as np
    with av.open(str(path), "w") as box:
        s = box.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 3 % 255, dtype=np.uint8), format="rgb24")
            for packet in s.encode(frame):
                box.mux(packet)
        for packet in s.encode():
            box.mux(packet)


def test_clip_info_is_none_for_a_file_that_is_not_a_video(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video")
    assert media_io.clip_info(bad) is None
    assert media_io.clip_info(tmp_path / "missing.mp4") is None


def test_a_long_prefix_and_postfix_are_kept_whole():
    prefix = "integrated_multimodal_description: Low quality video example: bad quality, bad anatomy, wrong action, bad audio, bad composition. [Shot 1]"
    postfix = "and then " * 40
    doc = store.clean({"trigger": prefix, "postfix": postfix, "items": []}, "cats")
    assert doc["trigger"] == prefix and len(prefix) > 80
    assert doc["postfix"] == postfix.strip() and len(postfix) > 80


def test_a_result_in_a_set_outlives_the_results_folder(tmp_path):
    results, bin_file = tmp_path / "results", tmp_path / "own.png"
    results.mkdir()
    (results / "a.mp4").write_bytes(b"clip")
    find = lambda src: next((p for p in (results / src["filename"], store.kept(src)) if p and p.is_file()), None)      # noqa: E731
    doc, _ = store.add("one", [out("a.mp4", label="liked"), {"src": {"kind": "bin", "id": "a" * 12}}, out("never.mp4")])
    store.keep(doc["items"], find)
    (results / "a.mp4").unlink()
    src = doc["items"][0]["src"]
    assert find(src).read_bytes() == b"clip"
    store.keep(doc["items"], find)                                          # again: nothing to do
    store.save("one", {**doc, "items": []})
    assert store.kept(src), "Undo can still bring the item back"
    store.save("one", doc)
    store.forget_unused()
    assert store.kept(src)
    (store._dir() / "broken.json").write_text("{", encoding="utf-8")
    store.save("one", {**doc, "items": []})
    store.forget_unused()
    assert store.kept(src), "a set that cannot be read may still hold it"
    (store._dir() / "broken.json").unlink()
    store.forget_unused()
    assert store.kept(src) is None
    assert store.kept({"kind": "output", "subfolder": "", "filename": "../sets/one.json"}) is None


def test_a_result_is_copied_where_the_disk_gives_no_second_name(tmp_path, monkeypatch):
    (tmp_path / "a.png").write_bytes(b"picture")
    monkeypatch.setattr(store.os, "link", lambda *a: (_ for _ in ()).throw(OSError("not on this disk")))
    doc, _ = store.add("one", [out("a.png")])
    store.keep(doc["items"], lambda src: tmp_path / src["filename"])
    assert store.kept(doc["items"][0]["src"]).read_bytes() == b"picture"


def test_a_damaged_set_is_kept_said_and_never_written_over(tmp_path, monkeypatch):
    from core import config, log
    said = []
    monkeypatch.setattr(config, "TRAINING_DIR", tmp_path)
    monkeypatch.setattr(log, "alert", lambda source, text: said.append(text))
    store.create("dogs")
    path = tmp_path / "sets" / "dogs.json"
    path.write_text('{"items": [{"caption": "a brown dog"},]}', encoding="utf-8")
    before = path.read_bytes()
    assert store.summaries() == [] and store.summaries() == []
    assert len(said) == 1 and "dogs.json.bad" in said[0]
    for write in (lambda: store.create("dogs"), lambda: store.add("dogs", [])):
        with pytest.raises(ValueError, match="cannot be read"):
            write()
    assert path.read_bytes() == before == (tmp_path / "sets" / "dogs.json.bad").read_bytes()
