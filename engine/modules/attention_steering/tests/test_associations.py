import numpy as np
import pytest
import torch
from types import SimpleNamespace

from engine.models.h3.text_encoder import H3Config, H3TextEncoder, VisionConfig
from engine.modules.attention_steering import associations, idea_votes, phrases

WIDTH = 32


class Words:
    """One token a word."""
    def __init__(self):
        self.seen = {}

    def encode_text(self, text):
        return [self.seen.setdefault(w, 1 + len(self.seen)) for w in text.replace(".", " .").replace(",", " ,").split()]


@pytest.fixture(scope="module")
def reader():
    torch.manual_seed(0)
    cfg = H3Config(vocab_size=2000, hidden_size=WIDTH, intermediate_size=48, num_hidden_layers=5, num_attention_heads=2, num_key_value_heads=1,
                     head_dim=16, mrope_section=(4, 2, 2),
                   vision=VisionConfig(hidden_size=16, depth=1, num_heads=2, intermediate_size=16))
    model = H3TextEncoder(cfg, dtype=torch.float32)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=.3)
    model.compute_dtype = torch.float32
    return model.eval(), Words()


def run_for(parts, prompt, seed=1, learned=None, **values):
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
    assert 1 <= len(chosen) <= 4 and out.shape[1] > x.shape[1]
    assert torch.equal(out[:, :x.shape[1]], x) and out.dtype == x.dtype
    assert run.values["steered_tags"].tolist() == [1] * out.shape[1]
    kept = run.captures["ideas_v2"]
    assert kept.shape == (idea_votes.ROOM, 2) and idea_votes.ideas_of({"rows": {"ideas_v2": kept}}) == [(k, KIND[NAME[k]]) for k in chosen]
    assert run.notes[0].startswith("Ideas added") and NAME[chosen[0]] in run.notes[0]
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
        return np.mean([target in [i for i, *_ in associations.draw(links, held, prompt, votes, s)] for s in range(300)])
    assert .8 > share({key: (20., 20.)}) > share({key: (6., 6.)}) > .25 > .05 > share({}) >= share({key: (-6., 6.)})
    links["scene"][7] = 3.
    assert share({key: (-6., 6.)}) < .05 < .2 < share({})                      # dislikes beat a strong link


def test_every_clip_has_a_probe_and_a_new_prompt_more(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    liked = {held.keys[m[3]]: (20., 20.) for m in held.members.values()}
    def probes(votes, rated):
        return [sum(p for *_, p in associations.draw(links, held, "a boxer", votes, s, rated=rated)) for s in range(200)]
    new, known, settled = probes({}, 0), probes({}, 40), probes(liked, 0)
    assert min(new) >= 1 and min(known) >= 1 and set(settled) == {1}
    assert np.mean(new) > 1.3 * np.mean(known)


def test_phrases_of_other_prompts_join_the_built_in_ones(reader):
    encoder, words = reader
    own = [["scene", "a paper boat"], ["action", "opens the window"], ["camera", "the camera follows the train"], ["scene", ""], ["other", "x"]]
    run = run_for(reader, "a boxer sits", learned={"ideas": {"own": own, "votes": {str(phrases.key("a paper boat")): [20., 20.]}}})
    seen = set()
    for seed in range(30):
        run.values["sampling_manifest"] = {"seed": seed}
        seen |= {held for held in associations.add(run)}
    assert phrases.key("a paper boat") in seen and "from your prompts" in " ".join(run.notes)
    held = associations.memory(encoder, words)
    count = len(held.names)
    assert held.names[held.base:] == ["a paper boat", "opens the window", "the camera follows the train"]
    assert all(len(held.members[k]) == held.unit[k].shape[1] == held.usual[0][1][k][0].shape[1] for k in phrases.KINDS)
    associations.add(run)
    assert len(held.names) == count                                            # read once
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    drawn = {i for s in range(300) for i, *_ in associations.draw(links, held, "a boxer", {phrases.key("a paper boat"): (9., 9.)}, s)}
    assert max(drawn) < held.base                                              # another key's phrases stay out
    run = run_for(reader, "a child sits on a swing", learned=run.learned)
    associations.add(run)
    assert "from your prompts" not in " ".join(run.notes)
    held._forget()
    assert all(len(held.members[k]) == held.unit[k].shape[1] == held.usual[1][1][k][1].shape[1] for k in phrases.KINDS)


def test_own_phrases_take_the_place_of_the_built_in_ones(reader):
    encoder, words = reader
    held = associations.memory(encoder, words)
    pieces = [("scene", f"a {w} lantern") for w in "red blue green old tall tiny round flat dark pale wet dry cold warm soft hard thin wide long short".split()]
    with torch.no_grad():
        mine = held.know(encoder, words, pieces)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    def share(own, votes={}):
        drawn = [(i, probe) for s in range(300) for i, _, probe in associations.draw(links, held, "a boxer", votes, s, own=own, rated=99) if held.kinds[i] == "scene"]
        return np.mean([i in own for i, probe in drawn if not probe]), np.mean([i in own for i, probe in drawn if probe]), {i for i, _ in drawn}
    few, many = share(set(sorted(mine)[:2])), share(mine)
    assert few[0] < .3 and many[0] > .95 and many[1] < .4                      # probes still come from everywhere
    liked = held.members["scene"][3]
    assert liked in share(mine, {held.keys[liked]: (9., 9.)})[2]
    held._forget()


def test_what_a_clip_just_had_comes_back_later(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    links["scene"][7] = 2.
    target = held.members["scene"][7]
    def share(resting):
        return np.mean([target in [i for i, *_ in associations.draw(links, held, "a boxer", {}, s, resting)] for s in range(300)])
    key = phrases.KEYS[target]
    assert share([{key}]) < share([set(), set(), {key}]) < share([])


def test_a_long_prompt_does_not_raise_every_link(reader):
    encoder, words = reader
    held = associations.memory(encoder, words)
    text = "a boxer sits in the corner while rain falls on the roof"
    for prompt in (text, " ".join([text] * 9)):
        with torch.no_grad():
            links = held.links(encoder, words, prompt)
        assert all(abs(float(x.median())) < 1e-5 for x in links.values())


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
    assert votes(quality="blurry") == [0, 0, 0]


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
