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
    assert 2 <= len(chosen) <= 4 and out.shape[1] > x.shape[1]
    assert torch.equal(out[:, :x.shape[1]], x) and out.dtype == x.dtype
    assert run.values["steered_tags"].tolist() == [1] * out.shape[1]
    assert run.captures["ideas_v1"].tolist() == [phrases.KEYS[i] for i in chosen]
    assert run.notes[0].startswith("Ideas added") and phrases.ALL[chosen[0]][1] in run.notes[0]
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
        return np.mean([target in associations.draw(links, held, prompt, votes, s) for s in range(300)])
    assert share({key: (6., 6.)}) > .5 > .05 > share({}) >= share({key: (-6., 6.)})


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


def row(ideas, reward, **faults):
    return {"rows": {"ideas_v1": np.array([phrases.key(i) for i in ideas])}, "reward": reward, "faults": faults}


def test_votes_go_to_the_kind_a_complaint_is_about():
    ideas = ("a suitcase", "starts running", "the camera tilts up")
    def votes(**faults):
        r = row(ideas, -1., **faults)
        return [np.sign(idea_votes.collect([r], [r]).get(str(phrases.key(i)), [0])[0]) for i in ideas]
    assert votes() == [-1, -1, -1]
    assert votes(composition="camera") == [1, 1, -1]
    assert votes(motion="wrong") == [1, -1, 1]
    assert votes(adherence="extra") == [-1, -1, -1]
    assert votes(quality="blurry") == [0, 0, 0]


def test_other_prompts_and_old_votes_count_less():
    new, old = row(["a suitcase"], 1.), row(["a suitcase"], -1.)
    total, weight = idea_votes.collect([old, new], [new])[str(phrases.key("a suitcase"))]
    assert .6 < total < 1. and 1.2 < weight < 1.35
    assert idea_votes.collect([{"rows": {}, "reward": 1.}], []) == {}
