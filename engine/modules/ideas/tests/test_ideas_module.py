"""Ideas as a feature of its own: what it notes for ratings, and the mode that leaves the prompt out."""
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from client import stations, taste
from engine.modules.ideas import ID, associations, idea_votes, server

Cond = namedtuple("Cond", "embeds token_tags")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_where_the_video_looks_at_an_idea_is_recorded(dtype):
    q, k = torch.zeros(2, 1, 2, 38, 8, dtype=dtype)
    k[:, :, 4, 0] = 1.                                       # the second idea
    q[:, :, 6 + 5, 0] = q[:, :, 6 + 16 + 5, 0] = 2.          # one place in both frames
    saved = {}
    server.looked_at(q, k, (0, 6), (6, 38), (2, 8, 8), [(2, 4), (4, 6)], saved)
    seen = saved["ideas_at_v1"]
    assert seen.shape == (idea_votes.ROOM, 16) and seen[1].argmax() == 5 and int((seen != 0).sum()) == 1
    server.looked_at(q, k, (0, 6), (6, 38), (2, 8, 8), [(2, 9)], untouched := {})
    assert not untouched


def test_the_module_declares_its_own_switch():
    ui = next(m for m in stations.ui_manifest({})["modules"] if m["id"] == ID)
    assert ui["kind"] == "ideas" and list(ui["settings"]) == ["enabled", "use", "beside", "beside_steps", "push", "first", "switch_at", "full_dictionary"]
    button = ui["settings"]["full_dictionary"]
    assert button["ui"] == "toggleButton" and button["default"] is False and button["off_label"] == "Read full dictionary"


def test_it_measures_and_changes_no_attention(monkeypatch):
    hooks = RunHooks()
    hooks.state.steps, hooks.state.step = 3, 1
    word = taste._marks({"adherence": "missing"}, {"words": "kite"})["words"]
    values = dict(spoken="Blue kite", text_tags=torch.tensor([0, 1, 1]), prompt=torch.randn(1, 3, 32), prompt_offsets=lambda: (1, [(0, 4), (4, 9)]))
    saved = {}
    monkeypatch.setattr(associations, "add", lambda run: run.values.update(idea_rows=[(2, 3)]) or [7])
    server.sample(SimpleNamespace(hooks=hooks, learned={"words": word}, values=values, settings={"enabled": True}, capture=saved.__setitem__, note=print))
    attend = hooks.wrap("attention", lambda q, k, v, info: (q, k, v))
    layout = SimpleNamespace(signature=(3, 2, 8, 8, 0), segments=[(0, 3, "text"), (3, 35, "video")])
    given = torch.randn(3, 1, 2, 35, 32)
    for block in (10, 25, 45):
        assert all(torch.equal(a, b) for a, b in zip(attend(*given, {"block_index": block, "layout": layout}), given))
    hooks.stepper()["step_after"][0](2, None, None)
    assert saved["ideas_at_v1"][0].any() and word[0] in saved["terms_k1"] and saved["cond"].shape == (32,)


def test_a_prompt_made_of_ideas_reads_like_one():
    ideas = [("scene", "a red kite"), ("scene", "an old pier"), ("look", "has round glasses"), ("action", "opens a box"), ("action", "waves"),
             ("action", "she reads a letter."), ("camera", "the camera slowly moves in"), ("sound", "distant thunder"), ("style", "soft warm light")]
    text, at = associations.as_prompt(ideas)
    assert text == ("A red kite, an old pier. The subject has round glasses. The subject opens a box, then waves. She reads a letter. "
                    "The camera slowly moves in. The sound of distant thunder. The video has soft warm light.")
    assert [text[a:b].lower() for a, b in at] == [p for _, p in ideas]


class Letters:
    """One token a character, so that places are easy to check."""
    def encode_text(self, text):
        return [1 + ord(c) % 1000 for c in text]

    @property
    def tokenizer(self):
        return SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=self.encode_text(text), offsets=[(i, i + 1) for i in range(len(text))]))


@pytest.fixture
def job():
    """A run with two rows of references before its prompt."""
    from .test_associations import tiny_reader
    encoder, words = tiny_reader()[0], Letters()
    told = []

    def encode(text):
        told.append(text)
        n = len(text)
        return Cond(torch.cat([torch.full((1, 2, 32), 7.), torch.full((1, n, 32), 3.)], 1), torch.cat([torch.zeros(2), torch.ones(n)]).long())

    notes, saved, prompt = [], {}, "A woman waits."
    first = Cond(torch.cat([torch.full((1, 2, 32), 7.), torch.full((1, len(prompt), 32), 5.)], 1).to(torch.bfloat16), torch.cat([torch.zeros(2), torch.ones(len(prompt))]).long())
    values = {"reader": lambda work: work(encoder, words), "encode": encode, "spoken": prompt, "prompt": first.embeds, "text_tags": first.token_tags,
              "sampling_manifest": {"seed": 1}, "placed": {"spans": [1]}}
    own = [["scene", "a red kite"], ["scene", "an old pier"], ["action", "opens a box"], ["sound", "distant thunder"]]
    run = SimpleNamespace(values=values, learned={"ideas": {"own": own}}, settings={"enabled": True, "use": "only"}, notes=notes, note=notes.append,
                          saved=saved, capture=lambda k, v: saved.update({k: v.numpy()}), told=told, first=first)
    return run


def test_only_the_ideas_and_the_references_reach_the_model(job):
    got = associations.add(job)
    out = job.values["steered_prompt"]
    text, = job.told
    assert got and out.dtype == torch.bfloat16 and out.shape[1] == 2 + len(text) == job.values["steered_tags"].numel()
    assert (out[:, :2] == 7).all() and (out[:, 2:] == 3).all(), "the references stay in front, no row of the prompt is left"
    assert "woman" not in text and any(p in text.lower() for p in ("kite", "pier", "opens a box", "thunder"))
    names = {associations.phrases.key(p): p for _, p in job.learned["ideas"]["own"]}
    for (key, _), (a, b) in zip(idea_votes.ideas_of({"rows": job.saved}), job.values["idea_rows"]):
        if key in names:
            assert text[a - 2:b - 2].lower() == names[key], "a rating finds the rows of the idea it is about"
    assert job.values["own_prompt"] is False and job.values["placed"] is None and job.values["prompt_dropped"]
    assert job.values["chunk_prompt"] is job.values["steered_prompt"], "a corrector gets no word of the prompt either"
    later = job.values["with_ideas"]("A dog runs on a beach.", job.first.embeds, job.first.token_tags)
    assert (later[0][:, 2:] == 3).all() and "dog" not in job.told[-1], "a later prompt of the clip is left out too"


def test_without_an_idea_the_prompt_stays(job):
    job.learned = {"ideas": {"own": []}}
    job.values["spoken"] = "Still."
    assert associations.add(job) == [] and "steered_prompt" not in job.values and "prompt_dropped" not in job.values


def test_words_the_model_never_read_get_no_credit():
    said = np.array([11, 0])
    def clip(dropped):
        return {"reward": 1., "rows": {"said_v1": said, "ideas_v2": idea_votes.record([(12, "scene")]).numpy(), **({"prompt_dropped_v1": np.ones(1, np.uint8)} if dropped else {})}}
    assert set(idea_votes.collect([clip(False)], [])["votes"]) == {"11", "12"}
    assert set(idea_votes.collect([clip(True)], [])["votes"]) == {"12"}


def test_exaggerate_moves_the_ideas_further_from_the_prompt_and_leaves_references(job):
    job.settings = {"enabled": True, "use": "exaggerate", "push": 2.}
    assert associations.add(job)
    out = job.values["steered_prompt"]
    assert out.dtype == torch.bfloat16 and job.values["prompt_dropped"] and (out[:, :2] == 7).all()
    assert torch.allclose(out[:, 2:].float(), torch.tensor(3. + 2. * (3. - 5.))), "the ideas, then twice their distance from the prompt's rows"
    assert any("exaggerated" in n for n in job.notes)
    later = job.values["with_ideas"]("A dog runs.", job.first.embeds, job.first.token_tags)
    assert torch.allclose(later[0][:, 2:].float(), torch.tensor(-1.))


@pytest.mark.parametrize("goes,turns", [("ideas", [False, False, False, True, True, True, True, True, True, True]),
                                         ("prompt", [True, True, True, False, False, False, False, False, False, False])])
def test_switch_between_gives_the_prompt_its_share_of_the_steps(job, goes, turns):
    job.hooks = RunHooks()
    job.settings = {"enabled": True, "use": "switch", "first": goes, "switch_at": .3}
    assert associations.add(job)
    given = job.values["steered_prompt"]
    assert "prompt_dropped" not in job.values and job.values["own_prompt"] is False and (given[:, 2:] == 3).all()
    got = [job.hooks.text_switch(step, 10, given) for step in range(10)]
    assert [g is not None for g in got] == turns
    other = next(g for g in got if g is not None)
    assert other[0] is job.first.embeds and other[1] is job.first.token_tags
    assert job.hooks.text_switch(0, 10, torch.zeros(1)) is None, "a text it did not make is left alone"
    one_step = job.hooks.text_switch(0, 1, given)
    assert (one_step is None) == (goes == "ideas")
