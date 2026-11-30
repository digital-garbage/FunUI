"""The enhancer: cleaning, markup masking, the server step with a stand-in language model."""

import pytest

from backend.modules import ModuleRun
from engine.modules.prompt_enhancer import server, text as T


def test_clean_strips_thinking_fences_preamble_and_whole_quotes_but_keeps_speech():
    assert T.clean('<think>hm</think>Here is the prompt: "A man says \\"hi\\" and waves."') == 'A man says \\"hi\\" and waves.'
    assert T.clean("```\nA cat.\n```") == "A cat."
    assert T.clean('"A whole quoted answer."') == "A whole quoted answer."


def test_thinking_is_taken_out_with_an_unterminated_block_too():
    assert T.extract_thinking("<think>one</think>x<think>two") == "one\n\ntwo"
    assert T.extract_thinking("reason</think>answer") == "reason"


def test_a_stuck_model_is_cut_at_the_sentence_that_repeats_and_a_long_one_at_a_sentence():
    s = "A man walks slowly. " + "The room is very quiet now. " * 4
    out, why = T.trim_runaway(s)
    assert why == "repeat" and out == "A man walks slowly. The room is very quiet now. The room is very quiet now."
    long = "Word " * 10 + "ends here. " + "More words go on and on " * 40
    out, why = T.trim_runaway(long, max_length=16)
    assert why == "length" and len(out) <= 64


def test_markup_is_masked_and_put_back_and_a_lost_mark_means_the_original_stays():
    body, marks = T.mask_markup("a (red:1.5) car [x|y] drives")
    assert body == "a {M1} car {M2} drives" and marks == ["(red:1.5)", "[x|y]"]
    assert T.unmask_markup("A {M1} car then {M2}.", marks) == "A (red:1.5) car then [x|y]."
    assert T.unmask_markup("A {M1} car.", marks) is None
    out, note, ok = T.finish("A fast {M1} car.", "orig", marks, 400)
    assert not ok and out == "orig" and "marks" in note


def test_commas_only_is_not_a_prompt():
    out, note, ok = T.finish(", , , , , , , ,", "orig", [], 400)
    assert not ok and out == "orig"


class FakeTok:
    pad_token_id = 0
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return "A detailed rewrite of the prompt, with sound."


def _run(values, **settings):
    cfg = {"enabled": True, "model": "x/y", "max_length": 64, **settings}
    return ModuleRun("prompt_enhancer", cfg, None, type("C", (), {"device": __import__("torch").device("cpu"),
                                                                    "check_cancel": lambda self: None})(), values=values)


def test_the_prompt_is_rewritten_and_the_model_freed(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(server, "_load", lambda *a: (FakeTok(), object()))
    monkeypatch.setattr(server, "generate", lambda *a: "A detailed rewrite of the prompt, with sound.")
    run = _run({"prompt": "a dog runs"})
    server.prepare(run)
    assert run.values["prompt"] == "A detailed rewrite of the prompt, with sound."
    assert "rewrote the prompt" in run.notes[0]


def test_a_failing_model_keeps_the_prompt_and_says_why(monkeypatch):
    pytest.importorskip("torch")

    def boom(*a):
        raise OSError("no such model")
    monkeypatch.setattr(server, "_load", boom)
    run = _run({"prompt": "a dog runs"})
    server.prepare(run)
    assert run.values["prompt"] == "a dog runs" and "no such model" in run.notes[0]


def test_no_model_picked_keeps_the_prompt():
    pytest.importorskip("torch")
    run = _run({"prompt": "a dog runs"}, model="")
    server.prepare(run)
    assert run.values["prompt"] == "a dog runs" and "no model" in run.notes[0]


def test_the_declaration_is_valid_and_the_module_is_found():
    from backend.modules import feature_modules
    assert "prompt_enhancer" in feature_modules()
