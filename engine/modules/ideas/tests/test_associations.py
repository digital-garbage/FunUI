import random

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from engine.models.h3.text_encoder import H3Config, H3TextEncoder, VisionConfig
from engine.modules.ideas import associations, company, idea_votes, own_ideas, phrases

WIDTH = 32
ALL = range(len(phrases.ALL))


class Words:
    """One token a word."""
    def __init__(self):
        self.seen = {}

    def encode_text(self, text):
        return [self.seen.setdefault(w, 1 + len(self.seen)) for w in text.replace(".", " .").replace(",", " ,").split()]


@pytest.fixture(scope="module")
def reader():
    return tiny_reader()


def tiny_reader():
    torch.manual_seed(0)
    cfg = H3Config(vocab_size=2000, hidden_size=WIDTH, intermediate_size=48, num_hidden_layers=5, num_attention_heads=2, num_key_value_heads=1,
                     head_dim=16, mrope_section=(4, 2, 2),
                   vision=VisionConfig(hidden_size=16, depth=1, num_heads=2, intermediate_size=16))
    model = H3TextEncoder(cfg, dtype=torch.float32)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=.3)
    model.compute_dtype = torch.float32
    return model.eval(), Words()


OWN = [[kind, phrase] for kind, phrase in phrases.ALL]              # as if the user had written them


def run_for(parts, prompt, seed=1, learned=None, **values):
    learned = {"ideas": {"own": OWN, **((learned or {}).get("ideas") or {})}}
    encoder, words = parts
    x = torch.randn(1, len(words.encode_text(prompt)), WIDTH)
    notes, captures = [], {}
    values = {"reader": lambda work: work(encoder, words), "spoken": prompt, "prompt": x, "text_tags": torch.ones(x.shape[1], dtype=torch.long),
              "sampling_manifest": {"seed": seed}, **values}
    return SimpleNamespace(values=values, learned=learned, note=notes.append, notes=notes, captures=captures,
                           capture=lambda k, v: captures.update({k: v.numpy()}))


def test_filling_up_a_batch_changes_no_state(reader):
    encoder, _ = reader
    taps = associations._taps(encoder)
    assert taps == (3, 4, 5)
    with torch.no_grad():
        both = associations._read(encoder, [[5, 6, 7], [8, 9, 10, 11, 12]], taps)
        alone = associations._read(encoder, [[5, 6, 7]], taps)
    torch.testing.assert_close(both[0, :, :3], alone[0], rtol=1e-4, atol=1e-4)


def test_ideas_are_added_after_an_untouched_prompt(reader):
    run = run_for(reader, "a boxer sits in the corner")
    chosen = associations.add(run)
    out, x = run.values["steered_prompt"], run.values["prompt"]
    assert 1 <= len(chosen) <= idea_votes.ROOM and out.shape[1] > x.shape[1]
    assert torch.equal(out[:, :x.shape[1]], x) and out.dtype == x.dtype
    assert run.values["steered_tags"].tolist() == [1] * out.shape[1]
    kept = run.captures["ideas_v2"]
    assert kept.shape == (idea_votes.ROOM, 2) and idea_votes.ideas_of({"rows": {"ideas_v2": kept}}) == [(k, KIND[NAME[k]]) for k in chosen]
    assert run.notes[0].startswith("Ideas added") and not any(NAME[k] in run.notes[0] for k in chosen)      # can be shared without the words
    assert run.notes[1].startswith("Idea words") and all(NAME[k] in run.notes[1] for k in chosen)
    again = run_for(reader, "a boxer sits in the corner")
    assert associations.add(again) == chosen                                   # the same seed gives the same ideas
    assert len({tuple(associations.add(run_for(reader, "a boxer sits in the corner", seed=s))) for s in range(6)}) > 1


def test_rows_take_the_type_and_place_of_the_prompt(reader):
    run = run_for(reader, "a boxer sits in the corner")
    run.values["prompt"] = run.values["prompt"].to(torch.bfloat16)
    associations.add(run)
    assert run.values["steered_prompt"].dtype == torch.bfloat16
    if torch.cuda.is_available():
        run.values.pop("steered_prompt")
        run.values["prompt"] = run.values["prompt"].cuda()
        associations.add(run)
        assert run.values["steered_prompt"].device.type == "cuda"


def test_a_likely_idea_follows_the_votes(reader):
    encoder, words = reader
    held = associations.memory(encoder, words)
    prompt = "a boxer sits in the corner"
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    target = held.members["scene"][7]
    key = phrases.KEYS[target]
    def share(votes):
        return np.mean([target in [i for i, *_ in associations.draw(links, held, prompt, votes, s, ALL)] for s in range(300)])
    assert .95 > share({key: (6., 6.)}) > .25 > .05 > share({}) >= share({key: (-6., 6.)})
    assert share({key: (99., 99.)}) < .95                                       # never a sure thing
    links["scene"][7] = 3.
    assert share({key: (-6., 6.)}) < .05 < .2 < share({})                      # dislikes beat a strong link


def test_every_clip_has_a_probe_and_a_new_prompt_more(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    liked = {held.keys[m[3]]: (20., 20.) for m in held.members.values()}
    def probes(votes, rated):
        return [sum(p for *_, p in associations.draw(links, held, "a boxer", votes, s, ALL, rated=rated)) for s in range(200)]
    new, known, settled = probes({}, 0), probes({}, 40), probes(liked, 0)
    assert min(new) >= 1 and min(known) >= 1 and set(settled) == {1}
    assert np.mean(new) > np.mean(known) and np.mean(new) < 1.3


def test_only_the_users_phrases_are_drawn(reader):
    encoder, words = reader
    associations.memory(encoder, words)._forget()
    own = [["scene", "a paper boat"], ["action", "opens the window"], ["camera", "the camera follows the train"], ["scene", ""], ["other", "x"]]
    run = run_for(reader, "a boxer sits", learned={"ideas": {"own": own}})
    seen = set()
    for seed in range(30):
        run.values["sampling_manifest"] = {"seed": seed}
        seen |= set(associations.add(run))
    mine = [x for x in own_ideas.cut("a boxer sits")]
    assert seen == {phrases.key(p) for _, p in own[:3]}                        # and nothing the prompt says itself
    held = associations.memory(encoder, words)
    assert sorted(held.names[held.base:]) == sorted(p for _, p in own[:3] + mine)      # read once
    assert all(len(held.members[k]) == held.unit[k].shape[1] == held.usual[0][1][k][0].shape[1] for k in phrases.KINDS)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    shares = [len(associations.draw(links, held, "a boxer", {phrases.key("a paper boat"): (99., 99.)}, s, {held.base})) for s in range(200)]
    assert set(shares) == {1}  # a sole eligible phrase is always selected
    held._forget()
    assert all(len(held.members[k]) == held.unit[k].shape[1] == held.usual[1][1][k][1].shape[1] for k in phrases.KINDS)


@pytest.mark.parametrize("prompt, own", [("a child", OWN)])
def test_nothing_to_draw_adds_nothing_and_says_why(reader, prompt, own):
    run = run_for(reader, prompt, learned={"ideas": {"own": own}})
    assert associations.add(run) == [] and "steered_prompt" not in run.values
    assert len(run.notes) == 1 and run.notes[0].startswith("Ideas: none added, ")


def test_a_prompt_gets_its_own_pieces_only_without_others(reader):
    held = associations.memory(*reader)
    held._forget()
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    names = [phrases.ALL[i][1] for i in held.members["scene"]]
    own, other = names.index("a suitcase"), names.index("a train")
    links["scene"][own], links["scene"][other] = 9., 1.5
    a, b = held.members["scene"][own], held.members["scene"][other]
    drawn = [i for s in range(300) for i, *_ in associations.draw(links, held, "A suitcase.", {}, s, {a, b})]
    assert drawn.count(a) == 0 and drawn.count(b) > 50
    assert any(associations.draw(links, held, "A suitcase.", {}, s, {a}) for s in range(9))


def test_a_prompt_about_children_gets_only_its_own_pieces(reader):
    own = OWN + [["action", "builds a sandcastle"]]
    seen = set()
    for seed in range(12):
        seen |= set(associations.add(run_for(reader, "A child builds a sandcastle.", seed=seed, learned={"ideas": {"own": own}})))
    assert seen and seen <= {phrases.key("builds a sandcastle"), phrases.key("a sandcastle")}
    associations.memory(*reader)._forget()


def test_strong_and_liked_ideas_bring_more_of_them(reader):
    held = associations.memory(*reader)
    weak = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    strong = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    for x in strong.values():
        x[:12] = 3.
    liked = {held.keys[i]: (9., 9.) for m in held.members.values() for i in m[:12]}
    def count(links, votes={}):
        return [len(associations.draw(links, held, "", votes, s, ALL, rated=99)) for s in range(200)]
    a, b, c = count(weak), count(strong), count(weak, liked)
    assert max(b + c) <= idea_votes.ROOM and min(np.mean(b), np.mean(c)) > 5 > np.mean(a) >= 1


def test_what_a_clip_just_had_comes_back_later(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    links["scene"][7] = 2.
    target = held.members["scene"][7]
    def share(resting):
        return np.mean([target in [i for i, *_ in associations.draw(links, held, "a boxer", {}, s, ALL, resting)] for s in range(300)])
    key = phrases.KEYS[target]
    assert share([{key}]) < share([set(), set(), {key}]) < share([])


def test_a_long_prompt_does_not_raise_every_link(reader):
    encoder, words = reader
    held = associations.memory(encoder, words)
    text = "a boxer sits in the corner while rain falls on the roof"
    for prompt in (text, " ".join([text] * 9)):
        with torch.no_grad():
            links = held.links(encoder, words, prompt)
        assert all(abs(float(x[:sum(i < held.base for i in held.members[k])].median())) < 1e-5 for k, x in links.items())


def test_another_prompt_of_the_clip_gets_ideas_too(reader):
    run = run_for(reader, "a boxer sits in the corner")
    chosen = associations.add(run)
    x, tags = torch.randn(1, 5, WIDTH), torch.ones(5, dtype=torch.long)
    extend = run.values["with_ideas"]
    same, same_tags = extend("a boxer sits in the corner", x, tags)
    added = run.values["steered_prompt"][:, run.values["prompt"].shape[1]:]
    assert torch.equal(same[:, 5:], added) and len(same_tags) == same.shape[1]
    other, other_tags = extend("a train leaves", x.to(torch.bfloat16), tags)
    assert other.dtype == torch.bfloat16 and other.shape[1] > 5 and len(other_tags) == other.shape[1]
    kept = [k for k, _ in idea_votes.ideas_of({"rows": run.captures})]
    assert kept[:len(chosen)] == chosen             # a rating is about all ideas of the clip


def test_a_rating_changes_the_ideas_of_the_same_seed(reader):
    seen = {tuple(associations.add(run_for(reader, "a boxer sits", learned={"ideas": {"clips": n}}))) for n in range(5)}
    assert len(seen) > 1


def test_what_the_prompt_says_is_not_drawn_again():
    assert associations._said("A woman holds a letter.", "a letter")
    assert associations._said("She was wiping her tears away", "tears")
    assert not associations._said("A woman holds a letter.", "a suitcase")
    assert not associations._said("A person looks into the camera", "the camera zooms in on the face")


def test_a_look_does_not_contradict_the_prompt():
    prompt = "Subjects: Ann, a woman with short red hair and a green coat."
    assert associations._against(prompt, "has long black hair") and associations._against(prompt, "has a white coat")
    assert not associations._against(prompt, "has red hair") and not associations._against(prompt, "has round glasses")
    assert not associations._against(prompt, "looks shy") and not associations._against("A person waits.", "has long black hair")


def test_no_reader_or_swapped_prompts_add_nothing(reader):
    run = run_for(reader, "a boxer", reader=None)
    assert associations.add(run) == [] and "steered_prompt" not in run.values
    run = run_for(reader, "a boxer", options=lambda: ["other"])
    assert associations.add(run) == [] and "steered_prompt" not in run.values


KIND = {phrase: kind for kind, phrase in phrases.ALL}
NAME = {phrases.key(phrase): phrase for phrase in KIND}


def row(ideas, reward, **faults):
    return {"rows": {"ideas_v2": idea_votes.record([(phrases.key(i), KIND[i]) for i in ideas]).numpy()}, "reward": reward, "faults": faults}


def test_votes_go_to_the_kind_a_complaint_is_about():
    ideas = ("a suitcase", "starts running", "the camera tilts up")
    def votes(**faults):
        r = row(ideas, -1., **faults)
        return [np.sign(idea_votes.collect([r], [r])["votes"].get(str(phrases.key(i)), [0])[0]) for i in ideas]
    assert votes() == [-1, -1, -1]
    assert votes(composition="camera") == [1, 1, -1]
    assert votes(motion="wrong") == [1, -1, 1]
    assert votes(adherence="extra") == [-1, -1, -1]
    assert votes(adherence="missing") == [-1, -1, -1]
    assert votes(quality="blurry") == [0, 0, 0]


def voted(rows):
    got = idea_votes.collect(rows, rows)["votes"]
    return {i: got.get(str(phrases.key(i)), [0., 0.]) for i in ("a suitcase", "a train", "an umbrella", "deep snow")}


def test_a_complaint_goes_to_the_idea_with_the_record():
    alone = voted([row(["a suitcase", "a train"], -1., adherence="extra")])
    assert alone["a suitcase"][0] == pytest.approx(alone["a train"][0]) and -1 < alone["a train"][0] < 0
    rows = [row(["a train", "an umbrella"], 1.), row(["a train", "deep snow"], 1.), row(["a suitcase", "an umbrella"], -1.), row(["a suitcase", "deep snow"], -1.),
            row(["a suitcase", "a train"], -1., adherence="extra")]
    got = voted(rows)
    assert got["a suitcase"][0] < -2 and got["a train"][0] > 1                 # the train was in good clips
    assert min(got["an umbrella"][0], got["deep snow"][0]) > got["a suitcase"][0] / 2
    rows[0]["reward"] = rows[1]["reward"] = -1.                                # changed ratings change who is to blame
    assert voted(rows)["a train"][0] < 0


def test_the_marked_region_points_at_an_idea():
    seen = np.zeros((idea_votes.ROOM, 16), dtype=np.float16)
    seen[0] = seen[1] = np.linspace(0, 1, 16)
    seen[1, 5] = 9.
    marked = row(["a suitcase", "a train"], -1., adherence="extra")
    marked["rows"]["ideas_at_v1"], marked["marks"] = seen, {"cell": 5}
    got = voted([marked])
    assert got["a train"][0] < 1.5 * got["a suitcase"][0] < 0
    marked["rows"]["ideas_at_v1"] = np.full_like(seen, np.nan)
    assert voted([marked])["a train"] == voted([marked])["a suitcase"]


def test_a_word_carries_its_ratings_to_other_phrases(reader):
    held = associations.memory(*reader)
    names, keys = ["has a red scarf", "red light", "opens the door", "has a green scarf"], [1, 2, 3, 4]
    apart = torch.eye(4)[None]
    def wish(votes):
        return associations.wishes(apart, names, keys, votes, associations.word_votes(names, keys, votes)).tolist()
    a, b, c, d = wish({1: (3., 3.)})
    assert a > b > 0 and a > d > 0 and c == 0
    a, b, c, d = wish({1: (3., 3.), 4: (-3., 3.)})                             # the scarf cancels out, red and green are what differs
    assert a > 0 > d and b > 0
    assert associations._stems("lights") == associations._stems("the light")


def test_a_word_marked_as_missing_is_asked_for_again(reader):
    plan = {"ideas": {"own": [["scene", "a train"]], "missing": [["action", "opens the window"], ["scene", "a kite"]]}}
    run = run_for(reader, "A woman opens the window.", learned=plan)
    for seed in range(5):
        run.values["sampling_manifest"] = {"seed": seed}
        assert set(associations.add(run)[:2]) == {phrases.key("opens the window"), phrases.key("a kite")}
    assert run.notes[-2].count("was missing") == 2
    run.notes.clear()
    x = run.values["prompt"]
    run.values["with_ideas"]("The woman opens a window. The train leaves.", x, run.values["text_tags"])
    assert run.notes[0].count("was missing") <= 1                              # a later prompt has not lost what it does not ask for
    first, last = run.values["idea_rows"][0]
    assert first == run.values["prompt"].shape[1] and last > first
    associations.memory(*reader)._forget()


def test_phrases_are_sorted_by_what_they_are_close_to(reader):
    held = associations.memory(*reader)
    names = ["high contrast", "a suitcase", "a forest path"]
    kinds = held._sort(*reader, names)
    assert kinds[1] == "scene" and set(kinds) <= set(phrases.KINDS) - {"look"}
    held.sorted["odd thing"] = "style"
    at = held.know(*reader, [("scene", "odd thing")])
    assert [held.kinds[i] for i in at] == ["style"] and held.know(*reader, [("scene", "odd thing")]) == at
    held._forget()
    assert not held.sorted

def test_other_prompts_and_old_votes_count_less():
    new, old = row(["a suitcase"], 1.), row(["a suitcase"], -1.)
    total, weight = idea_votes.collect([old, new], [new])["votes"][str(phrases.key("a suitcase"))]
    assert .6 < total < 1. and 1.2 < weight < 1.35
    assert idea_votes.collect([{"rows": {}, "reward": 1.}], []) == {}


def test_clips_are_counted_not_ideas():
    a, b = row(["a suitcase", "a train"], 1.), row(["a suitcase"], -1.)
    got = idea_votes.collect([a, {"rows": {}, "reward": 1.}, b], [a, b])
    assert got["clips"] == 2
    assert got["resting"] == [[str(phrases.key("a suitcase"))], [str(phrases.key(i)) for i in ("a suitcase", "a train")]]


def test_a_rewritten_prompt_gives_its_pieces_in_the_same_run(reader):
    text = "A paper boat drifts past a rusty pier."
    run = run_for(reader, text, learned={"ideas": {"typed": own_ideas.digest("A boat.")}})
    run.learned["ideas"]["own"] = []
    seen = {k for s in range(8) if not run.values.update(sampling_manifest={"seed": s}) for k in associations.add(run)}
    assert phrases.key("a paper boat") in seen and bytes(run.captures["prompt_text"].tolist()).decode() == text
    run = run_for(reader, text, learned={"ideas": {"typed": own_ideas.digest(text)}})
    associations.add(run)
    assert "prompt_text" not in run.captures
    associations.memory(*reader)._forget()


def test_ideas_of_a_clip_do_not_repeat_each_other(reader):
    held = associations.memory(*reader)
    held._forget()
    own = held.know(*reader, [("action", "packs a suitcase"), ("action", "opens a letter"), ("scene", "a suitcase")])
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    for s in range(60):
        names = [held.names[i] for i, *_ in associations.draw(links, held, "", {}, s, own)]
        assert not {"a suitcase", "packs a suitcase"} <= set(names)
    held._forget()


def test_later_prompts_of_a_clip_keep_its_looks_and_are_rated_too(reader):
    associations.memory(*reader)._forget()
    own = [["look", "has a red scarf"], ["look", "looks calm"], ["style", "soft daylight"], ["action", "opens a box"], ["action", "waves slowly"], ["scene", "a train"], ["scene", "a lamp"]]
    kept = 0
    for seed in range(12):
        run = run_for(reader, "a boat", seed=seed, learned={"ideas": {"own": own, "typed": own_ideas.digest("a boat")}})
        associations.add(run)
        begun = [k for k, kind in idea_votes.ideas_of({"rows": run.captures}) if kind in ("look", "style")]
        x, tags = run.values["prompt"], run.values["text_tags"]
        assert "prompt_text" not in run.captures
        run.notes.clear()
        run.values["with_ideas"]("A dog finds a hat.", x, tags)
        assert all({phrases.key(p): p for _, p in own}[k] in run.notes[-1] for k in begun)
        assert bytes(run.captures["prompt_text"].tolist()).decode() == "A dog finds a hat."
        rated = idea_votes.ideas_of({"rows": run.captures})
        assert len(rated) == len(set(rated)) and {k for k, _ in rated} >= {phrases.key(p) for p in run.notes[-1].split(": ", 1)[1].split("; ")}
        run.notes.clear()
        run.values["with_ideas"]("A child waits.", x, tags)
        assert not begun or not any("scarf" in n or "calm" in n for n in run.notes)
        kept += bool(begun)
    assert kept
    associations.memory(*reader)._forget()


def test_added_actions_are_one_sequence_in_the_order_that_works(reader, monkeypatch):
    # Both actions are relevant here. Weak links rarely add a second action.
    monkeypatch.setattr(associations.Memory, "links", lambda self, *args: {
        k: torch.full((len(m),), 3.) for k, m in self.members.items()})
    held = associations.memory(*reader)
    held._forget()
    own = [["action", "opens a box"], ["action", "waves slowly"]]
    a, b = (phrases.key(p) for _, p in own)
    def acts(order, prompt="a boat"):
        seen = []
        for seed in range(25):
            run = run_for(reader, prompt, seed=seed, learned={"ideas": {"own": own, "order": order}})
            associations.add(run)
            if "order_v1" in run.captures:
                seen.append(tuple(run.captures["order_v1"][:2].tolist()))
                assert run.captures["order_v1"].shape == (associations.ORDERED,) and "as a sequence" in run.notes[0]
                spans = run.values["idea_rows"]
                assert spans[-1][1] == run.values["steered_prompt"].shape[1] and all(x[1] == y[0] for x, y in zip(spans, spans[1:]))
        return seen
    assert set(acts([])) == {(a, b), (b, a)}                                     # nothing known: both are tried
    assert set(acts([[a, b, .5]])) == {(a, b)} and set(acts([[a, b, -.8], [b, a, .1]])) == {(b, a)}
    assert acts([[a, b, -1.], [b, a, -1.]]) == []                                 # a mess in both orders: not together
    i, j = (held.names.index(p) for _, p in own)
    with torch.no_grad():
        first, second = held.chain(*reader, [i, j])
        torch.testing.assert_close(first, held.rows[i], rtol=.02, atol=.02)
    assert len(second) > len(held.rows[j]) and not torch.allclose(second[-1], held.rows[j][-1], atol=.02)
    held._forget()


def test_an_action_follows_what_the_prompt_does(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    m = held.members["action"]
    def share(score):
        return np.mean([m[5] in [i for i, *_ in associations.draw(links, held, "", {}, s, set(m), order={(1, held.keys[m[5]]): score}, before=[1])] for s in range(120)])
    assert share(-1.) < .05 < .2 < share(1.)


def test_orders_are_learned_from_ratings():
    a, b, c = 11, 12, 13
    def clip(keys, reward, **faults):
        return {"rows": {"order_v1": np.array([*keys, 0, 0])}, "reward": reward, "faults": faults}
    def scores(rows, written=()):
        return {(x, y): s for x, y, s in idea_votes.orders(rows, rows, {a, b, c}, dict(written))}
    assert scores([], {(a, b): 2})[a, b] > 0 > scores([], {(b, a): 2, (a, b): 1})[a, b]
    got = scores([clip([a, b], 1.), clip([b, a], -1.)])
    assert got[a, b] > .3 and got[b, a] < -.3
    assert scores([clip([a, b], -1.), clip([a, b], -1.)], {(a, b): 1})[a, b] < 0          # ratings beat the order in a prompt
    assert scores([clip([a, b], -1., quality="blurry")]) == {}
    assert scores([clip([a, 99], 1.)]) == {}                                     # not an action it knows


def test_a_complaint_always_draws_an_idea_of_its_kind(reader):
    held = associations.memory(*reader)
    links = {k: torch.full((len(m),), -3.) for k, m in held.members.items()}
    def cameras(**more):
        return sum(any(held.kinds[i] == "camera" for i, *_ in associations.draw(links, held, "", {}, s, set(ALL), rated=40, **more)) for s in range(40))
    assert cameras(wanted={"camera"}) == 40 > cameras()


def test_words_of_the_prompt_are_only_drawn_when_nothing_else_is_left(reader):
    held = associations.memory(*reader)
    prompt = "a suitcase stands in deep snow"
    own = {i for i in ALL if held.names[i] in ("a suitcase", "deep snow")}
    links, liked = {k: torch.full((len(m),), 3.) for k, m in held.members.items()}, {held.keys[i]: (20., 20.) for i in own}
    def drawn(mine):
        return {i for s in range(40) for i, *_ in associations.draw(links, held, prompt, liked, s, mine)}
    assert len(own) == 2 and not drawn(set(ALL)) & own                         # however much they are liked
    assert drawn(own) == own
    for text, kind, again in (("deep snow", "scene", True), ("heavy snow", "scene", True), ("snow lanterns", "scene", False), ("opens the suitcase", "action", False),
                              ("stands still", "action", True), ("an umbrella", "scene", False)):
        assert associations._repeats(prompt, text, kind) is again, text


def test_two_ideas_that_ruin_each_other_are_not_mixed(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    a, b = held.members["scene"][3], held.members["style"][3]
    pair = tuple(sorted((held.keys[a], held.keys[b])))
    def share(score):
        got = [{i for i, *_ in associations.draw(links, held, "", {held.keys[a]: (20., 20.)}, s, {a, *held.members["style"][:8]}, mixes={pair: score})} for s in range(80)]
        return np.mean([b in x for x in got if a in x])
    assert share(-.9) == 0 < share(0.) < share(.9)


def test_a_complaint_asks_for_another_idea_of_its_kind_until_it_is_gone():
    still, moved, busy, fine = (row(["a train"], r, **f) for r, f in ((-1., {"motion": "little"}), (-1., {"composition": "camera"}), (-1., {"motion": "excessive"}), (1., {})))
    blurry, missing = row(["a train"], -1., quality="blurry"), row(["a train"], -1., adherence="missing")
    assert idea_votes.wanted([still]) == ["action"] and idea_votes.wanted([still, moved]) == ["camera"] and idea_votes.wanted([busy]) == []
    assert idea_votes.wanted([still, missing]) == ["action"] and idea_votes.wanted([still, blurry]) == [] == idea_votes.wanted([still, fine])
    assert idea_votes.wanted([still, row(["a train"], -1.)]) == ["action"]


def test_mixes_come_from_ratings():
    keys = {n: phrases.key(n) for n in ("a suitcase", "a train", "an umbrella", "deep snow")}
    rows = [row(["a suitcase", "a train"], -1.), row(["a suitcase", "a train"], -1.), row(["a suitcase", "deep snow"], 1.), row(["a train", "deep snow"], 1.),
            row(["a suitcase", "deep snow"], 1.), row(["a train", "deep snow"], 1.)]
    got = {frozenset(x[:2]): x[2] for x in idea_votes.mixes(rows, rows)}
    assert got[frozenset((keys["a suitcase"], keys["a train"]))] < -.5            # good apart, bad together
    assert idea_votes.mixes(rows[:1], rows[:1]) == []


OFFERED = [("scene", "a tall window"), ("scene", "a sandy beach"), ("scene", "soft rain"), ("look", "red coat"), ("scene", "an old window")]


def test_an_idea_is_judged_by_the_words_around_it():
    around = [[[0], 1, [[2, 1.]]], [[1], -1, [[2, -1.]]]] * 3
    window, beach, neither = (associations.beside(p, around, OFFERED) for p in ("she waits at the windows", "waves roll over the beach", "a red train"))
    assert window["soft rain"] > .3 > -.3 > beach["soft rain"] and neither == {}
    assert window["rain"] > .3 > -.3 > beach["rain"]                          # so other phrases with the word learn too
    assert associations.beside("a window", [[[0], 1, [[2, 1.]]]] * 4, OFFERED)["soft rain"] == 0   # good everywhere is what votes are for
    assert associations.beside("a window", [], OFFERED) == {} and associations.beside("a window", [[[99], 1, [[77, 1.]]]], OFFERED) == {}


def test_surroundings_change_what_is_drawn(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    m = held.members["scene"][:6]
    def share(value):
        got = [{i for i, *_ in associations.draw(links, held, "", {}, s, set(m), context={held.names[m[2]]: value})} for s in range(80)]
        return np.mean([m[2] in x for x in got])
    assert share(-.9) < share(0.) < share(.9)


def test_rated_clips_are_sent_with_the_words_around_their_ideas():
    key = {p: phrases.key(p) for _, p in OFFERED}
    def clip(said, idea, reward, **faults):
        return {"rows": {"said_v1": np.array([key[said], 0, 123]), "ideas_v2": idea_votes.record([(key[idea], "scene")]).numpy()}, "reward": reward, "faults": faults}
    rows = [clip("a tall window", "soft rain", 1.), clip("a sandy beach", "soft rain", -1.), clip("a sandy beach", "soft rain", 0.)]
    beach, window = idea_votes.around(rows, OFFERED)
    assert window == [[0], 1, [[2, 1.]]] and beach[:2] == [[1], -1] and beach[2][0][0] == 2 and beach[2][0][1] < 0
    assert idea_votes.around([clip("a tall window", "soft rain", -1., adherence="missing")], OFFERED)[0][1] == 0
    assert len(idea_votes.around(rows * 200, OFFERED)) == idea_votes.AROUND and idea_votes.around([], OFFERED) == []


def test_a_run_uses_the_words_around_rated_ideas():
    reader = tiny_reader()                       # its own: the word numbers of a shared one, and so the draw, depend on the tests before this one
    at = {p: i for i, (_, p) in enumerate(OWN)}
    idea = "deep snow"
    def often(vote):
        around, hits = [[[0], vote, [[at[idea], float(vote)]]], [[1], -vote, [[at[idea], -float(vote)]]]] * 4, 0
        for clips in range(25):
            run = run_for(reader, OWN[0][1], learned={"ideas": {"around": around, "clips": clips}})
            hits += phrases.key(idea) in associations.add(run)
        return hits
    assert often(1) > often(-1)


def test_a_long_dictionary_is_read_over_several_runs(reader, monkeypatch):
    held = associations.memory(*reader)
    held._forget()
    monkeypatch.setattr(associations, "BATCH", 20)
    monkeypatch.setattr(associations, "PATIENCE", -1.)
    own = [["scene" if i % 2 else "action", f"{a} {b}"] for i, (a, b) in enumerate((a, b) for a in "maro telu sorin bindo calto drumi".split() for b in "lopa tines verda denko mori satu piko roshe".split())]
    learned, left = {"ideas": {"own": own}}, []
    for _ in range(3):
        run = run_for(reader, "a boat", learned=learned)
        associations.add(run)
        left += [int(n.split(", ")[1].split()[0]) for n in run.notes if "wait for the next runs" in n]
        assert len(held.names) == len(held.kinds) == len(held.rows) == len(held.keys)
    assert left == sorted(left, reverse=True) and len(left) == 2 and left[1] < left[0] < len(own)
    assert held.know(*reader, [tuple(own[-1])]) and not held.waiting            # the latest phrases came first
    assert all(len(held.members[k]) == held.unit[k].shape[1] for k in phrases.KINDS)
    held._forget()


@torch.no_grad()
def test_disliked_action_can_rest_only_with_an_alternative(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    target = phrases.ALL.index(("action", "starts running"))

    links["action"][held.members["action"].index(target)] = 3.  # strong enough to compete despite unrelated complaints
    def frequency(reward, nearby, alternative=True):
        history = [row(["starts running"], reward) for _ in range(12)]
        plan = idea_votes.collect(history, history if nearby else [])
        votes = {int(k): v for k, v in plan["votes"].items()}
        local = {int(k): v for k, v in plan["local_votes"].items()}
        pool = {target, phrases.ALL.index(("scene", "a gym"))} if alternative else {target}
        return sum(target in {i for i, *_ in associations.draw(links, held, "A runner waits.", votes, seed, pool,
                                                               rated=plan["here"], local_votes=local)} for seed in range(100))

    disliked, elsewhere, liked = frequency(-1, True), frequency(-1, False), frequency(1, True)
    assert disliked < elsewhere < liked and disliked < 10
    assert frequency(-1, True, False) == 100


def test_draw_is_independent_of_phrase_cache_order(reader):
    held = associations.memory(*reader)
    own = [("action", "raises a blue umbrella"), ("action", "unfolds a yellow map")]

    @torch.no_grad()
    def draws(warm):
        held._forget()
        if warm:
            held.know(*reader, own[:1])
        mine = held.know(*reader, own)
        links = held.links(*reader, "A train stops.")
        return [[held.names[i] for i, *_ in associations.draw(links, held, "A train stops.", {}, s, mine)]
                for s in range(12)]

    assert draws(False) == draws(True)


@pytest.mark.parametrize("opening", [True, False])
def test_first_ideas_in_timed_prompt_can_be_rated(reader, opening):
    from engine.modules.ideas import server
    prompt = "A paper boat waits." if opening else "Still."
    run = run_for(reader, prompt, learned={"ideas": {"own": [], "typed": own_ideas.digest(prompt)}},
                  streaming=None)
    hooks = {}
    run.settings = {}
    run.hooks = SimpleNamespace(state=SimpleNamespace(steps=8, step=7, probing=False), add=hooks.__setitem__)
    server.sample(run)
    run.values["timed_opening"] = opening
    run.values.pop("prepare_ideas")()
    assert "ideas_v2" not in run.captures
    if opening:
        assert "timed_opening" in run.captures
    else:
        hooks["step_after"](7, None, None)
    x = run.values["prompt"]
    added, _ = run.values["with_ideas"]("A train stops near a red bridge. A bird flies over the river.", x, run.values["text_tags"])
    assert added.shape[1] > x.shape[1]
    hooks["attention"](lambda *args: None, None, None, None, {"block_index": 10})
    hooks["step_after"](7, None, None)
    assert not any(k == phrases.key("a paper boat") for k, _ in idea_votes.ideas_of({"rows": run.captures}))


def test_only_eligible_phrases_can_bridge_to_a_learned_partner(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    a, b, c = (phrases.ALL.index(("scene", n)) for n in ("a loaf of bread", "a gym", "a piano"))
    links["scene"][held.members["scene"].index(a)] = 4.
    pair = tuple(sorted((held.keys[a], held.keys[b])))
    def share(pool, score):
        return sum(b in {i for i, *_ in associations.draw(links, held, "A loaf of bread.", {}, seed, pool,
                                                           mixes={pair: score})} for seed in range(100))
    assert share({a, b, c}, 1.) > 80 > share({b, c}, 1.) == share({a, b, c}, 0.)


def test_negated_words_lose_direct_and_related_links(reader, monkeypatch):
    held = associations.memory(*reader)
    seen = []
    def links(encoder, tokenizer, text):
        seen.append(text)
        return {k: torch.full((len(m),), 3. if "storm" in text else 1.) for k, m in held.members.items()}
    monkeypatch.setattr(held, "_links", links)
    prompt = "A village without a storm but with music."
    links = held.links(*reader, prompt)
    assert "music" in seen[-1] and "storm" not in seen[-1] and links["scene"].max() < 0
    assert not associations.exclusions("Not only clouds but also rain.")
    pool = {phrases.ALL.index(("scene", n)) for n in ("a piano", "falling rain")}
    for seed in range(20):
        picks = associations.draw(links, held, "No rain.", {}, seed, pool)
        assert [held.names[i] for i, *_ in picks] == ["a piano"]


def test_full_dictionary_finishes_all_batches_even_without_time_left(reader, monkeypatch):
    held = associations.memory(*reader)
    held._forget()
    monkeypatch.setattr(associations, "BATCH", 2)
    monkeypatch.setattr(associations, "PATIENCE", -1.)
    own = [["action", "opens the " + n] for n in ("door", "box", "gate", "window", "letter")]
    run = run_for(reader, "A boat.", learned={"ideas": {"own": own, "full_dictionary": True}})
    assert associations.add(run)
    assert not held.waiting and all(p in held.names for _, p in own)
    assert any("full dictionary ready" in n for n in run.notes)
    held._forget()


def test_an_action_invites_variations_but_not_a_second_copy(reader):
    held = associations.memory(*reader)
    held._forget()
    ideas = [("action", p) for p in ("waves a hand", "hand waving", "hand grab", "waves both hands")]
    ideas += [("scene", "a handshake"), ("scene", "a piano")]
    with torch.no_grad():
        pool = held.know(*reader, ideas)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    def samples(prompt):
        return [{held.names[i] for i, *_ in associations.draw(links, held, prompt, {}, seed, pool)}
                for seed in range(120)]
    hand = samples("A hand.")
    assert all(hand) and all(not {"waves a hand", "hand waving"} <= row for row in hand)
    assert {"hand grab", "hand waving", "a handshake"} <= set.union(*hand)
    assert sum(row == {"a piano"} for row in hand) < 12
    waving = samples("Someone waves a hand.")
    assert all(waving) and not set.union(*waving) & {"waves a hand", "hand waving"}
    assert {"waves both hands", "hand grab", "a handshake"} <= set.union(*waving)
    held._forget()


def test_only_what_the_prompt_rules_out_is_excluded():
    seen = associations.exclusions
    assert seen("No music, no dialogue.") == ("music", "dialogue")
    assert seen("A village without rain or wind and a dog barks.") == ("rain or wind",)
    assert seen("He stands not moving as the crowd cheers.") == ("moving",)
    assert seen("She doesn't wear a hat while she walks.") == ("wear a hat",)
    assert not seen("She never stops smiling. The bus does not come. He runs without losing the ball. No longer afraid.")


@torch.no_grad()
def test_an_idea_beside_a_negation_stays_available(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    pool = {phrases.ALL.index(("scene", n)) for n in ("a piano", "falling rain")}
    picks = {held.names[i] for seed in range(40) for i, *_ in associations.draw(links, held, "Nobody moves without stopping the falling rain.", {}, seed, pool)}
    assert "a piano" in picks
    for seed in range(20):
        assert [held.names[i] for i, *_ in associations.draw(links, held, "It isn't falling rain and the lamp glows.", {}, seed, pool)] == ["a piano"]


TALE = ["a hand", "a handshake", "a bright office", "a long meeting", "a wild party", "cold drinks", "a stone bridge", "a grey goat"]
SCENES = [("a hand", "a handshake"), ("a handshake", "a bright office"), ("a bright office", "a long meeting"), ("a long meeting", "a wild party"),
          ("a wild party", "cold drinks"), ("a stone bridge", "a grey goat")]


@torch.no_grad()
def pulled(reader, prompt="A hand.", votes=None, mixes=None, own=None, seeds=60, kinds=None, scenes=SCENES, kept=()):
    held = associations.memory(*reader)
    held._forget()
    ideas = [((kinds or {}).get(p, "scene"), p) for p in TALE]
    pool = held.know(*reader, ideas)
    number = {held.names[i]: i for i in pool}
    if own is not None:
        pool = {number[p] for p in own}
    votes = {phrases.key(p): v for p, v in (votes or {}).items()}
    mixes = {tuple(sorted(map(phrases.key, x))): v for x, v in (mixes or {}).items()}
    together = [[phrases.key(p) for p in s] for s in scenes]
    first = [(number["a handshake"], 1., False)]
    out = []
    for seed in range(seeds):
        ideas, trail = associations.pull_in(first, held, prompt, pool, together, votes, {}, [], mixes, seed, [number[p] for p in kept])
        assert ideas[:1] == first and [i for i, *_ in ideas] == (trail[0] if trail else [first[0][0]])
        out.append([held.names[i] for i, *_ in ideas])
    held._forget()
    return out


def test_one_idea_pulls_in_the_next(reader):
    got = pulled(reader)
    whole = ["a handshake", "a bright office", "a long meeting", "a wild party", "cold drinks"]
    assert all(x == whole[:len(x)] for x in got)
    assert whole in got and ["a handshake"] in got and len({len(x) for x in got}) >= 4
    assert got == pulled(reader)


def test_a_chain_respects_the_prompt_and_the_ratings(reader):
    def reached(name, **how):
        return sum(name in x for x in pulled(reader, **how))
    usual = reached("a bright office")
    assert not reached("a bright office", prompt="A hand, no office.")
    assert not reached("a long meeting", mixes={("a handshake", "a long meeting"): -.9})
    assert 0 < reached("a bright office", votes={"a bright office": (-6., 6.)}, seeds=200) < 200 * usual / 60 / 3
    assert not reached("a bright office", own=["a handshake", "a hand"])
    assert not reached("a long meeting", kinds={"a handshake": "style", "a long meeting": "style"})
    assert not reached("a long meeting", kinds={"a grey goat": "look", "a long meeting": "look"}, kept=["a grey goat"])


def test_a_chain_crosses_prompts_through_the_same_thing():
    words = {1: {"small", "office"}, 2: {"meeting"}, 3: {"office"}, 4: {"cake"}, 5: {"goat"}, 6: {"bridge"}}
    group = company.Company([[1, 2], [3, 4], [5, 6]], words)
    assert {2, 4} == set(group.pulls(1))
    habit = company.Company([[1, 2]] * 5 + [[1, 4]] + [[5, 6]] * 6, words)
    assert habit.pulls(1)[2] > 2 * habit.pulls(1)[4] and habit.pulls(99) == {}
    assert company.Company([], {}).pulls(1) == {}


def test_a_run_adds_the_chain_and_keeps_its_words_apart(reader):
    ideas = {"own": [["scene", p] for p in TALE], "together": [[TALE.index(a), TALE.index(b)] for a, b in SCENES]}
    runs = [run_for(reader, "A hand.", seed=s, learned={"ideas": ideas}) for s in range(12)]
    sizes = [len(associations.add(run)) for run in runs]
    notes = [n for run in runs for n in run.notes if n.startswith("Ideas added") and "pulled in" in n]
    assert max(sizes) > 2 and notes and not any(p in n for n in notes for p in TALE)
    assert any("One led to the next: " in n and " > " in n for run in runs for n in run.notes if n.startswith("Idea words"))
    associations.memory(*reader)._forget()


def test_a_prompt_about_children_starts_no_chain_to_other_prompts(reader):
    ideas = {"own": [["scene", p] for p in TALE], "together": [[TALE.index(a), TALE.index(b)] for a, b in SCENES]}
    for seed in range(10):
        run = run_for(reader, "A child shakes a hand in a garden.", seed=seed, learned={"ideas": ideas})
        got = associations.add(run)
        assert not {phrases.key(p) for p in TALE[1:]} & set(got)
    associations.memory(*reader)._forget()


def test_a_chain_moves_on_instead_of_retelling_one_prompt():
    scenes = [[1, 2, 3, 4, 5], [2, 6], [3, 7], [4, 8], [5, 9]]
    group = company.Company(scenes, {k: {f"word{k}"} for k in range(1, 10)})
    chains = [company.paths(group, [1], lambda k, had: 0., random.Random(seed), 9)[0] for seed in range(300)]
    moved = sum(any(k > 5 for k in x) for x in chains if len(x) > 1)
    assert moved > .5 * sum(len(x) > 1 for x in chains)
    assert all(len(set(x)) == len(x) <= company.LONGEST and 1 not in x for x in chains)


def test_chain_checks_orders_against_initial_and_intermediate_actions():
    names = ["opens a box", "waves slowly", "closes the window"]
    keys = list(map(phrases.key, names))
    held = SimpleNamespace(names=names, keys=keys, kinds=["action"] * 3)
    def paths(a, b, reverse):
        order = {(keys[a], keys[b]): -1., (keys[b], keys[a]): reverse}
        return [associations.pull_in([(0, 1., False)], held, "A room.", {0, 1, 2}, [keys[:2], keys[1:]],
                                     {}, {}, [], {}, seed, order=order)[1] for seed in range(60)]
    assert [[0, 1, 2]] in paths(0, 2, .5)
    assert not any(paths(0, 1, -1.))
    for start in (0, 1):
        assert [[0, 1]] in paths(start, 2, -1.) and [[0, 1, 2]] not in paths(start, 2, -1.)


def test_chain_uses_the_prompts_links_and_context_without_losing_the_only_choice():
    names = ["a lamp", "a flash of lightning"]
    keys = list(map(phrases.key, names))
    held = SimpleNamespace(names=names, keys=keys, kinds=["scene"] * 2, members={k: [0, 1] if k == "scene" else [] for k in phrases.KINDS},
                          unit={"scene": None})
    def reached(link, context=0.):
        fit = {}
        links = {"scene": torch.tensor([5., link])}
        associations.draw(links, held, "A room.", {}, 1, {0, 1}, context={names[1]: context}, chain_fit=fit)
        return sum(bool(associations.pull_in([(0, 1., False)], held, "A room.", {0, 1}, [keys],
                                             {}, {}, [], {}, seed, chain_fit=fit)[1]) for seed in range(100))
    assert 0 == reached(-12.) < reached(-1.5) < reached(0.) < reached(2.)
    assert reached(0., -.9) < reached(0.)
    assert associations.draw({"scene": torch.tensor([5., -12.])}, held, "A room.", {}, 1, {1})[0][0] == 1


def test_competing_paths_follow_ratings_explore_and_check_each_other():
    names = ["a hand", "a wave", "a cup", "a saucer", "a lamp", "a shade"]
    keys = list(map(phrases.key, names))
    held = SimpleNamespace(names=names, keys=keys, kinds=["scene"] * len(keys))
    groups = [keys[i:i+2] for i in (0, 2, 4)]
    initial = [(i, 1., False) for i in (0, 2, 4)]

    def draw(seed, liked=1, mixes=None):
        votes = {keys[liked]: (9., 9.), keys[5]: (-9., 9.)}
        got, trails = associations.pull_in(initial, held, "A room.", set(range(6)), groups,
                                           votes, {}, [], mixes, seed)
        extra = [i for i, *_ in got[3:]]
        assert extra == [path[1] for path in trails] and all(b == a + 1 for a, b in trails)
        return tuple(extra)

    runs = [draw(seed) for seed in range(1000)]
    assert runs == [draw(seed) for seed in range(1000)]
    first = [x[0] for x in runs if x]
    assert first.count(1) > 3 * first.count(3) and first.count(3) > 40
    assert () in runs and (1, 3) in runs and (3,) in runs
    assert 0 < sum(5 in x for x in runs) < 60
    assert sum(draw(seed, 3)[:1] == (3,) for seed in range(200)) > 100
    bad = {tuple(sorted((keys[1], keys[3]))): -.9}
    assert all(not {1, 3} <= set(draw(seed, mixes=bad)) for seed in range(100))


def test_dead_ends_shared_targets_and_room():
    group = company.Company([[1, 4], [2, 4], [3, 5], [4, 6]], {i: {str(i)} for i in range(1, 7)})
    def paths(seed, room):
        return company.paths(group, [1, 2, 3], lambda k, had: None if k == 5 else 1., random.Random(seed), room)
    assert paths(0, 0) == ([], [])
    assert all(len(paths(s, 1)[0]) <= 1 for s in range(100))
    runs = [paths(seed, 8)[0] for seed in range(200)]
    assert all(x in ([], [4], [4, 6]) for x in runs)
    assert runs.count([4]) + runs.count([4, 6]) > 160


@pytest.mark.parametrize("only", [False, True])
def test_shortcut_paths_reach_h3_and_rating_record(monkeypatch, tmp_path, only):
    from collections import namedtuple
    from client import learning, taste
    from core import shortcuts
    from engine.modules.ideas import ID, server as steering
    from engine.modules.streaming.tests.test_streaming import Fake, manifest, server, setup

    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    texts = ["A red balloon floats over a long table.", "An old desk stands in a bright office."]
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(replacements=texts)])
    settings = {"enabled": True, "full_dictionary": True, "use": "only" if only else "add"}
    job = dict(manifest(5), plan=[{"module": ID}], settings={ID: settings}, taste={"key": "test"}, inputs={"prompt": "Still."})
    sent, _, _ = learning.prepare(job)
    encoder, tokenizer = tiny_reader()
    tokenizer.tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=tokenizer.encode_text(text), offsets=[(0, 5), (5, 6)]))
    ctx, _, _ = setup(monkeypatch)
    cond = namedtuple("Condition", "embeds token_tags")
    monkeypatch.setattr(Fake, "decode", lambda m, v, a, **kw: (m.decode_video(v), m.decode_sound(a)), raising=False)
    monkeypatch.setattr(Fake, "text_encoder", encoder, raising=False)
    monkeypatch.setattr(Fake, "tokenizer", tokenizer, raising=False)
    read = []
    monkeypatch.setattr(Fake, "encode", lambda self, text, *a, **kw: read.append(text) or cond(torch.full((1, 2, WIDTH), float(len(read) - 1)), torch.ones(2, dtype=torch.long)))
    run = run_for((encoder, tokenizer), "Still.", learned=sent["learned"][ID])
    run.settings = settings

    def join(self, station, values=None, **kw):
        if station == "sample":
            run.values, run.hooks = values, self.hooks
            steering.sample(run)

    monkeypatch.setattr(ctx, "join", join)
    server.run(sent, ctx())
    received = Fake.seen[0]["cond"]
    rated = idea_votes.ideas_of({"rows": run.captures})
    assert any("pulled in" in n for n in run.notes), run.notes
    if only:
        assert read[0] == "Still." and len(read) == 2 and "still" not in read[1].lower()
        assert received.embeds.shape == (1, 2, WIDTH) and (received.embeds == 1).all(), "the model gets the text made of ideas, not the prompt"
        assert not run.values["own_prompt"] and torch.equal(run.values["chunk_prompt"], received.embeds)
        return
    assert len(rated) == len(run.values["idea_rows"])
    assert received.embeds.shape[1] == received.token_tags.numel() == run.values["idea_rows"][-1][1]
    assert torch.equal(received.embeds, run.values["steered_prompt"])
    assert not received.embeds[:, :2].any() and received.embeds[:, 2:].any()


def test_prompt_cues_reach_actions_and_weather_before_any_chain(reader, monkeypatch, tmp_path):
    from client import taste
    from core import shortcuts
    from engine.modules.ideas import client

    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    texts = ["Two people are standing. They are hugging each other.", "An umbrella. Soundscape: rain.",
             "They are standing. They are waving.", "She opens a book. Soundscape: music."]
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(replacements=texts)])
    prompt = "They are standing under an umbrella."
    request = SimpleNamespace(taste=taste.Handle("test"), prompt=prompt, cond=None, note=lambda _: None,
                              settings={"full_dictionary": True})
    plan = client.prepare(request)[0]["ideas"]
    held = associations.memory(*reader)
    held._forget()
    with torch.no_grad():
        pool = held.know(*reader, list(map(tuple, plan["own"])))
    groups = [[phrases.key(plan["own"][i][1]) for i in scene] for scene in plan["together"]]
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}

    def draws(text, scenes):
        return [{held.names[i] for i, *_ in associations.draw(links, held, text, {}, seed, pool, together=scenes)}
                for seed in range(120)]

    results = draws(prompt, groups)
    baseline = draws(prompt, [])
    def hits(rows, word):
        return sum(any(word in p for p in row) for row in rows)
    for word in ("hugging", "waving", "rain"):
        assert hits(results, word) > hits(baseline, word) + 35
    assert any(all(any(w in p for p in row) for w in ("hugging", "waving", "rain")) for row in results)
    assert not any({"is standing", "two people are standing.", "an umbrella"} & row for row in results)
    assert not hits(draws(prompt + " No rain.", groups), "rain")
    assert not hits(draws(prompt + " No hugging.", groups), "hugging")
    held._forget()


def test_sentence_is_one_idea_from_shortcut_to_conditioning_and_rating(reader, monkeypatch):
    from core import shortcuts

    sentence = ("A woman carefully opens a wooden box on the kitchen table and takes a folded map "
                "from a small pocket inside the beautifully decorated lid.")
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(replacements=[sentence])])
    groups, _ = own_ideas.shortcut_groups()
    full = ["action", sentence.lower()]
    assert full in groups[0] and len(sentence) > 120
    run = run_for(reader, "Still.", learned={"ideas": {"own": [full]}})
    assert associations.add(run) == [phrases.key(full[1])]
    assert idea_votes.ideas_of({"rows": run.captures}) == [(phrases.key(full[1]), "action")]
    start = run.values["prompt"].shape[1]
    end = start + len(reader[1].encode_text(" " + full[1]))
    assert run.values["idea_rows"] == [(start, end)]
    assert run.values["steered_prompt"].shape[1] == end
    associations.memory(*reader)._forget()


def test_all_24_ideas_keep_region_credit_and_older_clips_still_work():
    from engine.modules.ideas import server
    assert idea_votes.ROOM == 24
    q, k = torch.zeros(2, 1, 1, 40, 4)
    q[0, 0, 29, 0] = k[0, 0, 23, 0] = 2.
    saved = {}
    server.looked_at(q, k, (0, 24), (24, 40), (1, 8, 8), [(i, i + 1) for i in range(24)], saved)
    seen = saved["ideas_at_v1"].numpy()
    for size in (16, 24):
        ideas = [(i + 1, "action") for i in range(size)]
        row = {"marks": {"cell": 5}, "rows": {"ideas_v2": idea_votes.record(ideas, size).numpy(),
                                              "ideas_at_v1": seen[-size:]}}
        assert idea_votes.ideas_of(row) == ideas
        assert idea_votes._there(row, size)[-1] > 1


def test_24_complete_sentences_reach_the_reader_and_keep_separate_slots(reader, monkeypatch):
    # Take every optional draw to exercise the ceiling independently of probability.
    monkeypatch.setattr(random.Random, "random", lambda self: 0.)
    actions = ("opens doors, paints flowers, folds paper, ties ribbons, waters plants, reads books, "
               "catches balls, waves flags, stacks cups, draws stars, packs bags, cleans windows, "
               "lights candles, sorts cards, bakes bread, fixes clocks, builds bridges, wraps gifts, "
               "collects shells, gathers leaves, moves chairs, writes letters, makes tea, picks apples, "
               "washes dishes").split(", ")
    own = [["action", f"she {action}."] for action in actions]
    run = run_for(reader, "Still.", learned={"ideas": {"own": own}})
    got = associations.add(run)
    assert len(set(got)) == len(run.values["idea_rows"]) == 24
    assert list(run.captures["order_v1"]) == got
    assert idea_votes.ideas_of({"rows": run.captures}) == [(key, "action") for key in got]
    assert all(end - start >= 4 for start, end in run.values["idea_rows"])
    assert run.values["steered_prompt"].shape[1] == run.values["idea_rows"][-1][1]
    associations.memory(*reader)._forget()
