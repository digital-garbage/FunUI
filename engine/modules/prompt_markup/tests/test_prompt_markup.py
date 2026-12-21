"""Prompt markup and Alternating prompts on a tiny H3: weights bias attention, [a|b] options feed step edits and Step merging."""

import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3 import placing
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.noise_merge import server as merge
from engine.modules.prompt_alternatives import server as alternatives
from engine.modules.prompt_markup import server as markup_server
from shared import markup as mk


class FakeTokenizer:
    """One token per word; offsets are the word's characters."""

    class _Enc:
        def __init__(self, text):
            pos, self.offsets = 0, []
            for word in text.split(" "):
                self.offsets.append((pos, pos + len(word)))
                pos += len(word) + 1

    def __init__(self):
        self.tokenizer = self

    def encode(self, text, add_special_tokens=False):
        return self._Enc(text)

    def encode_text(self, text):
        return [0] * len(text.split(" ")) if text else []


def test_the_parser_strips_weights_and_options():
    got = mk.parse("a (red:1.3) car [x|y] go")
    assert got["clean"] == "a red car x while y go" and got["weighted"] == [(2, 5, 1.3)]
    assert got["variants"] == ["a red car x go", "a red car y go"]
    assert mk.parse("[x|y]", main="first")["clean"] == "x"


def test_words_are_placed_at_the_end_of_the_encoded_text_and_weights_become_a_bias():
    tok = FakeTokenizer()
    found = placing.spans_of(tok, "a red car go", [(2, 5, 1.5)], 10)
    assert found["base"] == 6 and found["spans"] == [(1, 2, 1.5)]
    assert placing.spans_of(tok, "a red car go", [(2, 5, 1.5)], 3) is None
    bias = markup_server.key_bias(found["spans"], found["base"], 20, torch.device("cpu"), torch.float32)
    assert bias.shape == (1, 1, 1, 20) and float(bias[..., 7]) > 0 and float(bias[..., 6]) == 0


def test_option_rows_replace_the_prompt_rows():
    tok = FakeTokenizer()
    base = torch.zeros(1, 7, 4)
    enc = lambda text: H3Conditioning(torch.ones(1, len(text.split(" ")) + 2, 4), torch.ones(len(text.split(" ")) + 2, dtype=torch.long))
    got = placing.option_embeds(enc, tok, base, 3, ["a b c d", "a b"])
    assert len(got) == 2 and torch.equal(got[0][:, :3], base[:, :3]) and torch.all(got[0][:, 3:] == 1)


def run_model(values, hooks, steps=4):
    model = tiny_h3(blocks=2)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks.state.steps = steps
    return model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                         torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)[0], cond


def test_a_weighted_phrase_changes_the_picture_and_no_weight_changes_nothing():
    values, hooks = {}, RunHooks()
    markup_server.prepare(ModuleRun("prompt_markup", {}, hooks, None, values=values))
    plain, cond = run_model(values, hooks)                                     # nothing placed yet: the hook stands aside
    values["placed"] = {"base": 1, "length": 4, "spans": [(0, 2, 3.0)]}
    hooks2 = RunHooks()
    markup_server.prepare(ModuleRun("prompt_markup", {}, hooks2, None, values=values))
    weighted, _ = run_model(values, hooks2)
    assert values["markup"] is True and not torch.allclose(plain, weighted) and torch.isfinite(weighted).all()


def test_alternating_steps_read_one_option_and_step_merging_answers_both():
    opt_a, opt_b = torch.randn(1, 4, 48), torch.randn(1, 4, 48)
    values = {"options": lambda: [opt_a, opt_b]}
    base_hooks = RunHooks()
    plain, _ = run_model(values, base_hooks)
    hooks, calls = RunHooks(), []
    alternatives.prepare(ModuleRun("prompt_alternatives", {"separate": True, "a_steps": "1", "b_steps": "2-3"}, hooks, None, values=values))
    alt, _ = run_model(values, hooks)
    assert not torch.allclose(plain, alt) and values["alternatives"]["separate"] is True
    hooks2 = RunHooks()
    run2 = ModuleRun("noise_merge", {"what": "answers", "steps": "2", "strength": 0.5, "fresh": 0.5, "seed": 5}, hooks2, None, values=values)
    merge.sample(run2)
    hooks2.add("model_call", lambda call, x, s, *r: (calls.append(hooks2.state.pinned), call(x, s, *r))[1])
    merged, _ = run_model(values, hooks2)
    assert torch.isfinite(merged).all() and not torch.allclose(plain, merged)
    assert calls.count(True) == 2 and any("both actions answered separately" in n for n in run2.notes)


def test_a_choice_inside_a_choice_and_stray_carriers_never_reach_the_prompt():
    got = mk.parse("[red|[big|small]] car")
    assert got["clean"] == "red while big while small car" and got["variants"] == ["red car", "big while small car"]
    got = mk.parse("⟦⟦red¦blue⟧ fire¦ice⟧ (now:1.2)")
    assert got["variants"] == ["red while blue fire now", "ice now"] and not set(got["clean"]) & set("⟦¦⟧")
    assert mk.parse("a ⟦red¦blue")["clean"] == "a red blue" and mk.parse("a⟧ b")["clean"] == "a b"
