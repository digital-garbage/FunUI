import json
from types import SimpleNamespace

import numpy as np
import pytest

from client import taste
from engine.modules.attention_steering import client, idea_votes, own_ideas, phrases

FULL = """Subjects: <Subject 1> is a tall woman with a red scarf, <Subject 2> is Marco, a man in a grey coat. Summary: They meet in an old harbor.
[Shot 1] <Subject 1> opens a wooden box, looks up and smiles at <Subject 2>. The camera slowly circles around <Subject 1>.
[Shot 2] Marco says, "I found a golden key in a cave." He walks past a rusty boat. A lamp swings above the door.
Soundscape: a ship's horn, waves."""


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    return taste.Handle("key")


def test_a_full_prompt_gives_things_actions_and_camera_moves():
    got = own_ideas.cut(FULL)
    by = {k: [p for kind, p in got if kind == k] for k in phrases.KINDS}
    assert {"an old harbor", "a wooden box", "a rusty boat", "a lamp"} <= set(by["scene"])
    assert {"opens a wooden box", "looks up", "walks past a rusty boat"} <= set(by["action"])
    assert by["camera"] == ["the camera slowly circles around the subject"]


def test_a_thing_is_cut_whole():
    assert [p for _, p in own_ideas.cut("There is a gull on a rusty railing. There is a lamp shining on a glass of water.")] == ["a gull", "a rusty railing", "is shining on a glass of water", "a lamp", "a glass of water"]


def test_looks_are_ideas_of_their_own():
    assert [p for k, p in own_ideas.cut(FULL) if k == "look"] == ["looks tall", "has a red scarf", "has a grey coat"]
    def looks(text):
        return [p for k, p in own_ideas.cut(text) if k == "look"]
    assert looks("She is shy and wears a green hat. He walks across a street in a black suit.") == ["looks shy", "has a green hat", "has a black suit"]
    assert looks("Characters: Ann, a young woman with long silver hair, tired eyes and a tattoo. Shot 1: She waits.") == ["has long silver hair", "has tired eyes", "has a tattoo"]
    assert looks("<Subject 1> is a girl with braids. She wears a blue dress.") == []
    assert ("scene", "a small orange cat") in own_ideas.cut("Subjects: A small orange cat. Summary: It sleeps.")


def test_sounds_and_everything_else_are_kept():
    got = own_ideas.cut(FULL + " A clock, no music.")
    assert [p for k, p in got if k == "sound"] == ["a ship's horn", "waves", "a clock"]
    got = own_ideas.cut("<Subject 1> is lying on messy sheets with a naughty, playful smile. <Subject 1> kisses <Subject 2> while warm light falls through the window. People look at them.")
    assert {("action", "is lying on messy sheets"), ("scene", "a naughty playful smile"), ("action", "kisses someone"), ("scene", "the window")} <= set(got)
    assert own_ideas.cut("Она открывает окно, на улице дождь.") == [("scene", "она открывает окно"), ("scene", "на улице дождь")]
    assert ("camera", "the scene is in slow motion") in own_ideas.cut("A dancer spins in slow motion under a glowing neon sign.")


def test_names_and_speech_stay_out():
    text = " ".join(p for _, p in own_ideas.cut(FULL)).lower()
    for word in ("marco", "key", "cave", "subject 1", "<", "says"):
        assert word not in text


@pytest.mark.parametrize("prompt", ["", "[a red car|a blue car]", "<Subject 1>", "\"Hello\"", "50% {x} // 3:2", "..."])
def test_odd_prompts_give_nothing(prompt):
    assert own_ideas.cut(prompt) == []


def test_pieces_reach_later_prompts_only(store):
    others, own = own_ideas.learn(store, "A woman opens a wooden box.")
    assert others == [] and ["scene", "a wooden box"] in [list(x) for x in own]
    assert own_ideas.learn(store, "A woman opens a wooden box.")[0] == []
    others, _ = own_ideas.learn(store, "A dog runs on a beach.")
    assert ["scene", "a wooden box"] in others


def test_a_frozen_key_learns_no_pieces_and_the_list_stays_short(store, monkeypatch):
    monkeypatch.setattr(own_ideas, "LIMIT", 5)
    for word in "box lamp chair clock vase kite".split():
        own_ideas.learn(store, f"There is a small {word}.")
    assert [p for _, p in own_ideas.read(store)] == [f"a small {w}" for w in "lamp chair clock vase kite".split()]
    taste.set_frozen("key", True)
    own_ideas.learn(store, "There is a green door.")
    assert "a green door" not in [p for _, p in own_ideas.read(store)]


def test_an_unreadable_list_starts_again(store):
    own_ideas.learn(store, "There is a small box.")
    own_ideas._file(store).write_text("{")
    assert own_ideas.read(store) == []


def test_children_are_never_carried_to_another_video():
    assert "boy" not in str(own_ideas.cut("A small boy opens a door. There is a girl near a tree.")) and own_ideas.about_children("a girl of about eight years")
    assert not own_ideas.about_children("A woman opens a letter.")


def test_the_words_stay_out_of_an_exported_key_and_go_when_it_is_cleared(store, tmp_path):
    import zipfile
    own_ideas.learn(store, "There is a small box.")
    taste.capture("key", "attention_steering", {"focus": [.01, .01]}, prompt_id="one")
    taste.rate("one", "liked")
    taste.export_key("key", tmp_path / "out.zip")
    assert zipfile.ZipFile(tmp_path / "out.zip").namelist() == ["attention_steering.npz"]
    taste.clear_kind("key", "attention_steering")
    assert own_ideas.read(store) == []


def test_a_rating_also_counts_for_what_the_prompt_said(store):
    run = SimpleNamespace(taste=store, prompt="There is a small box.", cond=None, note=lambda _: None)
    plan, capture = client.prepare(run)
    assert capture["said_v1"].shape == (own_ideas.SAID,) and plan["ideas"] == {"own": [["scene", "a small box"]]}      # from the first run on
    taste.capture("key", "attention_steering", {"focus": [.01, .01], **capture}, prompt_id="one")
    taste.rate("one", "disliked")
    run.prompt = "A dog runs on a beach."
    plan, _ = client.prepare(run)
    assert plan["ideas"]["own"][0] == ["scene", "a small box"] and ["action", "runs on a beach"] in plan["ideas"]["own"]
    total, weight = plan["ideas"]["votes"][str(phrases.key("a small box"))]
    assert total == -weight < 0
    json.dumps(plan["ideas"])
