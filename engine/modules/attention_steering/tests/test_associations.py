import numpy as np
import pytest
import torch
from types import SimpleNamespace

from engine.models.h3.text_encoder import H3Config, H3TextEncoder, VisionConfig
from engine.modules.attention_steering import associations, idea_votes, phrases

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
    assert np.mean(new) > 1.3 * np.mean(known)


def test_only_the_users_phrases_are_drawn(reader):
    encoder, words = reader
    own = [["scene", "a paper boat"], ["action", "opens the window"], ["camera", "the camera follows the train"], ["scene", ""], ["other", "x"]]
    run = run_for(reader, "a boxer sits", learned={"ideas": {"own": own}})
    seen = set()
    for seed in range(30):
        run.values["sampling_manifest"] = {"seed": seed}
        seen |= set(associations.add(run))
    assert seen == {phrases.key(p) for _, p in own[:3]}
    held = associations.memory(encoder, words)
    assert held.names[held.base:] == [p for _, p in own[:3]]                   # read once
    assert all(len(held.members[k]) == held.unit[k].shape[1] == held.usual[0][1][k][0].shape[1] for k in phrases.KINDS)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    shares = [len(associations.draw(links, held, "a boxer", {phrases.key("a paper boat"): (99., 99.)}, s, {held.base})) for s in range(200)]
    assert set(shares) == {0, 1} and .7 < np.mean(shares) < .95                # even the only idea there is leaves some clips alone
    held._forget()
    assert all(len(held.members[k]) == held.unit[k].shape[1] == held.usual[1][1][k][1].shape[1] for k in phrases.KINDS)


@pytest.mark.parametrize("prompt, own", [("a boxer sits", []), ("a child sits on a swing", OWN)])
def test_nothing_to_draw_adds_nothing_and_says_why(reader, prompt, own):
    run = run_for(reader, prompt, learned={"ideas": {"own": own}})
    assert associations.add(run) == [] and "steered_prompt" not in run.values
    assert len(run.notes) == 1 and run.notes[0].startswith("Ideas: none added, ")


def test_a_prompt_gets_its_own_pieces_without_crowding_out_others(reader):
    held = associations.memory(*reader)
    links = {k: torch.zeros(len(m)) for k, m in held.members.items()}
    names = [phrases.ALL[i][1] for i in held.members["scene"]]
    own, other = names.index("a suitcase"), names.index("a train")
    links["scene"][own], links["scene"][other] = 9., 1.5
    a, b = held.members["scene"][own], held.members["scene"][other]
    drawn = [i for s in range(300) for i, *_ in associations.draw(links, held, "A suitcase.", {}, s, {a, b})]
    assert drawn.count(a) > 50 and drawn.count(b) > 50


def test_a_prompt_about_children_gets_only_its_own_pieces(reader):
    own = OWN + [["action", "builds a sandcastle"]]
    seen = set()
    for seed in range(12):
        seen |= set(associations.add(run_for(reader, "A child builds a sandcastle.", seed=seed, learned={"ideas": {"own": own}})))
    assert seen == {phrases.key("builds a sandcastle")}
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
    assert max(a) <= 7 and max(b) > 7 and max(c) > 7 and max(b + c) <= idea_votes.ROOM
    assert np.mean(b) > 1.5 * np.mean(a) and np.mean(c) > 1.5 * np.mean(a)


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
