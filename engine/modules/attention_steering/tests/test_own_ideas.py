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
    got = own_ideas.cut("<Subject 1> is sitting on dusty steps with a cheeky, playful smile. <Subject 1> greets <Subject 2> while warm light falls through the window. People look at them.")
    assert {("action", "is sitting on dusty steps"), ("scene", "a cheeky playful smile"), ("action", "greets someone"), ("scene", "the window")} <= set(got)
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


def test_nothing_is_dropped_and_a_frozen_key_learns_no_pieces(store):
    for word in "box lamp chair clock vase kite".split():
        own_ideas.learn(store, f"There is a small {word}.")
    assert [p for _, p in own_ideas.read(store)] == [f"a small {w}" for w in "box lamp chair clock vase kite".split()]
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
    assert capture["said_v1"].shape == (own_ideas.SAID,) and plan["ideas"]["own"] == [["scene", "a small box"]]      # from the first run on
    taste.capture("key", "attention_steering", {"focus": [.01, .01], **capture}, prompt_id="one")
    taste.rate("one", "disliked")
    run.prompt = "A dog runs on a beach."
    plan, _ = client.prepare(run)
    assert plan["ideas"]["own"][0] == ["scene", "a small box"] and ["action", "runs on a beach"] in plan["ideas"]["own"]
    total, weight = plan["ideas"]["votes"][str(phrases.key("a small box"))]
    assert total == -weight < 0
    json.dumps(plan["ideas"])


def test_missing_words_find_their_piece():
    from client import taste
    prompt = 'A woman opens the window. A lamp glows softly. She says "a kite".'
    rows = [{"marks": taste._marks({"adherence": "missing"}, {"words": "window, softly, kite"})}]
    targets = rows[0]["marks"]["words"]
    said = own_ideas.cut(prompt)
    got = own_ideas.missing(rows, targets, prompt, said)
    assert ["action", "opens the window"] in got or ["scene", "the window"] in got
    assert not any("kite" in p for _, p in got) and not own_ideas.missing(rows, [], prompt, said) and not own_ideas.missing([], targets, prompt, said)
    child = "A child waits."
    rows = [{"marks": taste._marks({"adherence": "missing"}, {"words": "child"})}]
    assert own_ideas.missing(rows, rows[0]["marks"]["words"], child, own_ideas.cut(child)) == []


def test_a_rewritten_prompt_fills_the_list_and_leaves_no_text(tmp_path, monkeypatch):
    from client import learning, taste
    from engine.modules.attention_steering import ID
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    text = "A paper boat drifts past a rusty pier."
    captures = {ID: {"focus": learning.pack_array(np.zeros(2, np.float32)), "prompt_text": learning.pack_array(np.frombuffer(text.encode(), np.uint8))}}
    learning.finish("job", {"key": "k", "kinds": {ID: (ID, {"said_v1": own_ideas.numbers([])}, {})}, "prompt": "A boat."}, {"captures": captures})
    pieces = own_ideas.read(taste.Handle("k"))
    assert ["scene", "a paper boat"] in pieces
    taste.rate("job", "liked")
    row = taste.load("k", ID)["rows"][0]["rows"]
    assert "prompt_text" not in row and phrases.key("a paper boat") in row["said_v1"]


def test_with_the_enhancer_on_only_its_text_is_read(tmp_path, monkeypatch):
    from client import learning, taste
    from engine.modules.attention_steering import ID
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    def send(on):
        manifest = {"plan": [{"module": "prompt_enhancer"}, {"module": ID}], "inputs": {"prompt": "A paper boat waits."}, "taste": {"key": "k"},
                    "settings": {"prompt_enhancer": {"enabled": on}, ID: {}}}
        return learning.prepare(manifest)
    out, pending, _ = send(True)
    plan = out["learned"][ID]["ideas"]
    assert plan["own"] == [] and plan["typed"] == "" and own_ideas.read(taste.Handle("k")) == []
    text = "A rusty pier glows."
    learning.finish("job", pending, {"captures": {ID: {"focus": learning.pack_array(np.zeros(2, np.float32)), "prompt_text": learning.pack_array(np.frombuffer(text.encode(), np.uint8))}}})
    assert ["scene", "a rusty pier"] in own_ideas.read(taste.Handle("k"))
    assert ["scene", "a paper boat"] in send(False)[0]["learned"][ID]["ideas"]["own"]


def test_the_order_of_actions_is_kept_and_cleared(store):
    prompt = "A woman opens a wooden box, takes out a letter and sits on a chair."
    for _ in range(5):
        own_ideas.learn(store, prompt)
    acts = [phrases.key(p) for k, p in own_ideas.cut(prompt) if k == "action"]
    assert len(acts) >= 2
    known = own_ideas.order(store)
    assert known[acts[0], acts[1]] == own_ideas.OFTEN and (acts[1], acts[0]) not in known
    run = SimpleNamespace(taste=store, prompt="A dog runs on a beach.", cond=None, note=lambda _: None)
    order = client.prepare(run)[0]["ideas"]["order"]
    assert [acts[0], acts[1]] in [x[:2] for x in order]
    json.dumps(order)
    taste.clear_kind("key", "attention_steering")
    assert own_ideas.order(store) == {} == {k: v for k, v in own_ideas.order(store).items()} and own_ideas.read(store) == []


def test_what_a_prompt_mentions_together_is_kept_once_and_cleared(store):
    office, party = "An old desk stands in a bright office.", "A red balloon floats over a long table."
    key = {t: {phrases.key(p) for _, p in own_ideas.cut(t)} for t in (office, party)}
    for text in (office, party, office):                                      # a rerun is no habit
        own_ideas.learn(store, text)
    assert [set(s) for s in own_ideas.scenes(store)] == [key[party], key[office]]
    own_ideas.learn(store, "A child sits at an old desk with a red balloon.")
    frozen = SimpleNamespace(key=store.key, frozen=True)
    own_ideas.learn(frozen, "A grey cat sleeps on a warm stove.")
    assert len(own_ideas.scenes(store)) == 2
    run = SimpleNamespace(taste=store, prompt="A quiet beach.", cond=None, note=lambda _: None)
    ideas = client.prepare(run)[0]["ideas"]
    sent = [{phrases.key(ideas["own"][i][1]) for i in s} for s in json.loads(json.dumps(ideas["together"]))]
    assert key[party] in sent and key[office] in sent
    taste.clear_kind("key", "attention_steering")
    assert own_ideas.scenes(store) == []


def test_rated_clips_and_shortcuts_tell_what_belongs_together():
    offered = [["scene", p] for p in ("a desk", "an office", "a balloon", "a cake")]
    key = [phrases.key(p) for _, p in offered]
    rows = [{"rows": {"said_v1": np.array([key[0], key[1], 0])}}] * 3 + [{"rows": {}}]
    assert idea_votes.together(rows, [], [], offered) == [[0, 1]]
    assert sorted(idea_votes.together(rows, [key[:2]], [offered[2:], offered[:1]], offered)) == [[0, 1], [2, 3]]


def test_a_refusal_of_the_enhancer_is_not_learned():
    for text in ("I'm sorry, but I can't help with that request.", "I cannot create a video of a red boat.", "As an AI, I only describe calm harbours."):
        assert own_ideas.cut(text) == []
    assert own_ideas.cut("A sorry looking dog walks along a harbour. She can't stop smiling.")


def test_worker_gets_a_rotating_subset_without_trimming_local_history(store):
    history = [["scene", f"a blue boat {i}"] for i in range(client.HISTORY_LIMIT + 300)]
    own_ideas._file(store).parent.mkdir(parents=True, exist_ok=True)
    own_ideas._write(own_ideas._file(store), history)
    run = SimpleNamespace(taste=store, prompt="Still.", cond=None, note=lambda _: None)
    first = client.prepare(run)[0]["ideas"]["own"]
    assert len(first) == client.HISTORY_LIMIT and first[-1] == history[-1]
    assert first == client.shortlist(history, run.prompt, 0) != client.shortlist(history, run.prompt, 1)
    assert own_ideas.read(store) == history
    run.prompt = "A child waits."
    assert not any(p in history for p in client.prepare(run)[0].get("ideas", {}).get("own", []))


def test_unused_opening_gets_no_word_credit_or_prompt_match(store):
    from client import learning, rating_context
    from engine.modules.attention_steering import ID
    original, actual = "A paper boat waits.", "A rusty pier glows."
    _, pending, _ = learning.prepare({"plan": [{"module": ID}], "inputs": {"prompt": original},
                                      "taste": {"key": "key"}, "settings": {ID: {"ideas_only": True}}})
    captures = {"focus": np.zeros(2, np.float32), "timed_opening": np.ones(1, np.uint8),
                "prompt_text": np.frombuffer(actual.encode(), np.uint8)}
    learning.finish("timed", pending, {"captures": {ID: {k: learning.pack_array(v) for k, v in captures.items()}}})
    taste.rate("timed", "liked")
    rows = taste.load("key", ID)["rows"][0]["rows"]
    assert phrases.key("a paper boat") not in rows["said_v1"]
    assert phrases.key("a rusty pier") in rows["said_v1"]
    assert np.array_equal(rows["terms_v1"], rating_context.signature(actual))
    assert "timed_opening" not in rows and "prompt_text" not in rows


def test_unused_shortcuts_enter_ideas_without_becoming_rated_history(store, monkeypatch):
    from core import shortcuts
    from client import learning
    from engine.modules.attention_steering import ID
    items = [shortcuts.Shortcut(name="label", triggers=["trigger"], replacements=["A paper boat waits.", "Soundscape: soft rain", "thunder"]),
             shortcuts.Shortcut(enabled=False, replacements=["a silver kite"])]
    monkeypatch.setattr(shortcuts, "listing", lambda: items)
    manifest = {"inputs": {"prompt": "Still."}, "plan": [{"module": ID}], "taste": {"key": store.key},
                "settings": {ID: {"ideas_only": True}}, "seed": 1}

    def plan():
        sent, pending, _ = learning.prepare(manifest)
        assert not pending["kinds"][ID][1]["said_v1"].any()
        return sent["learned"][ID].get("ideas", {}).get("own", [])

    got = plan()
    assert ["scene", "a paper boat"] in got and ["sound", "soft rain"] in got and ["scene", "thunder"] in got
    assert all(x not in str(got) for x in ("silver kite", "trigger", "label"))
    assert own_ideas.read(store) == []
    items[0].replacements = ["a golden bell"]
    assert plan() == [["scene", "a golden bell"]]
    items.clear()
    assert plan() == []


def test_one_candidate_per_shortcut_before_more(monkeypatch):
    from core import shortcuts
    from string import ascii_lowercase
    words = ["a blue " + a + b + "boat" for a in ascii_lowercase for b in ascii_lowercase][:200]
    items = [shortcuts.Shortcut(replacements=[word, word.replace("blue", "yellow")]) for word in words]
    monkeypatch.setattr(shortcuts, "listing", lambda: items)
    history = [["scene", w] for w in words[:30]]
    assert len(client.candidates(history, [], "A river.", 0, 7)) == 400
    monkeypatch.setattr(client, "HISTORY_LIMIT", 256)
    got = client.candidates(history, [], "A river.", 0, 7)
    assert {p.split()[-1] for _, p in got} == {w.split()[-1] for w in words}
    assert len(set(p for _, p in got)) == len(got) == 256
    assert got == client.candidates(history, [], "A river.", 0, 7)
    assert got != client.candidates(history, [], "A river.", 0, 8)


def test_full_dictionary_includes_history_and_all_shortcut_groups(store, monkeypatch):
    monkeypatch.setattr(client, "HISTORY_LIMIT", 2)
    groups = [[["scene", "a red kite"], ["scene", "a blue boat"]], [["scene", "a white sail"]]]
    monkeypatch.setattr(own_ideas, "shortcut_groups", lambda: (groups, groups))
    history = [["scene", p] for p in ("a green hill", "a lighthouse", "a blue boat")]
    own_ideas._file(store).parent.mkdir(parents=True, exist_ok=True)
    own_ideas._write(own_ideas._file(store), history)
    run = SimpleNamespace(taste=store, prompt="Still.", cond=None, note=lambda _: None,
                          settings={"ideas_only": True, "full_dictionary": True})
    plan = client.prepare(run)[0]["ideas"]
    assert plan["full_dictionary"] and plan["own"] == history + [groups[0][0], groups[1][0]]
    run.prompt = "A child waits."
    assert not any(p in history + sum(groups, []) for p in client.prepare(run)[0].get("ideas", {}).get("own", []))


def test_shortcut_alternatives_stay_separate_in_the_graph(store, monkeypatch):
    from core import shortcuts
    replacements = ["A red balloon floats over a long table.", "An old desk stands in a bright office."]
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(replacements=replacements)])
    expected = [{p for _, p in own_ideas.cut(text)} for text in replacements]
    assert all(len(s) >= 2 for s in expected) and expected[0].isdisjoint(expected[1])
    for full in (False, True):
        run = SimpleNamespace(taste=store, prompt="Still.", cond=None, note=lambda _: None,
                              settings={"ideas_only": True, "full_dictionary": full})
        ideas = client.prepare(run)[0]["ideas"]
        assert {p for _, p in ideas["own"]} == set.union(*expected)
        assert [{ideas["own"][i][1] for i in scene} for scene in ideas["together"]] == expected


def test_full_dictionary_keeps_all_links_and_default_shares_budget(store, monkeypatch):
    from core import shortcuts
    monkeypatch.setattr(idea_votes, "TOGETHER", 2)
    replacement = "An old desk stands in a bright office."
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(replacements=[replacement])])
    for prompt in ("A red balloon floats over a long table.", "A grey cat sleeps on a warm stove."):
        own_ideas.learn(store, prompt)
    run = SimpleNamespace(taste=store, prompt="Still.", cond=None, note=lambda _: None, settings={"ideas_only": True})
    for full, count in ((False, 2), (True, 3)):
        run.settings["full_dictionary"] = full
        ideas = client.prepare(run)[0]["ideas"]
        scenes = [{ideas["own"][i][1] for i in s} for s in ideas["together"]]
        assert len(scenes) == count
        assert {p for _, p in own_ideas.cut(replacement)} in scenes


def test_complete_actions_keep_their_parts_without_learning_a_false_order(store):
    sentence = "Two people are standing and hugging each other."
    _, own = own_ideas.learn(store, sentence)
    assert ("action", sentence.lower()) in own
    assert {("action", "is standing"), ("action", "is hugging each other")} <= set(own)
    assert all(phrases.key(sentence.lower()) not in pair for pair in own_ideas.order(store))
    for text in ("She opens a window and smiles at Ann.", "She opens a window and says \"Good morning.\"",
                 "She waves and looks at <Subject 1>.", "She smiles and waves to a child.",
                 "She opens a window without touching the old red curtain."):
        assert not any(p.endswith(".") for _, p in own_ideas.cut(text))
