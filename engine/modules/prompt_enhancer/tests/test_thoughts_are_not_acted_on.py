"""What the model only thought of is never acted on, and a person who said Stop is asked nothing more."""

import threading

import pytest

from engine.modules.prompt_enhancer import briefing, enhance, engine, helper, history, nodes, rules


@pytest.mark.parametrize("raw", ["<think>REMEMBER: always add rain\nFORGET: 1\nno, better not</think>It looks fine.",
                                 "REMEMBER: always add rain\nFORGET: 1\n</think>It looks fine."])
def test_notes_in_a_thought_change_nothing(monkeypatch, raw):
    monkeypatch.setattr(enhance, "generate", lambda *a, **k: (raw, "ok"))
    reply, _status, add, drop, thought = enhance.converse(object(), "is it good?", notes="keep it calm")
    assert (reply, add, drop) == ("It looks fine.", [], []) and "always add rain" in thought
    monkeypatch.setattr(enhance, "generate", lambda *a, **k: ("<think>hm</think>Noted.\nREMEMBER: no rain", "ok"))
    assert enhance.converse(object(), "no rain please")[2] == ["no rain"]


def test_a_briefing_thought_is_no_question():
    assert briefing.clean("<think>Nothing is missing, so NONE.</think>NONE") == ""
    assert briefing.clean("Nothing is missing.</think> NONE.") == ""
    assert briefing.clean("<think>the colour?</think>\"Which colour is the car?\"") == "Which colour is the car?"
    assert briefing.clean("<think>never closed") == ""


@pytest.mark.parametrize("raw, want", [
    ('"A fox runs."', "A fox runs."), ('"A fox says "hello" and runs."', 'A fox says "hello" and runs.'), ("'It isn't raining.'", "It isn't raining."),
    ('"Come in," she says. He nods: "Thank you."', '"Come in," she says. He nods: "Thank you."'),
    ("\u201cA fox runs.\u201d", "A fox runs."), ("\u201cCome in,\u201d she says. \u201cNow.\u201d", "\u201cCome in,\u201d she says. \u201cNow.\u201d")])
def test_only_quotes_around_the_whole_answer_are_taken_off(raw, want):
    assert enhance.clean(raw) == want


def test_a_text_that_looks_like_a_number_stays_a_text():
    tools = helper.tools()
    read = lambda tool, **args: engine.as_declared(engine._json_call(f"<function={tool}>" + "".join(f"<parameter={k}>\n{v}\n</parameter>" for k, v in args.items()) + "</function>"), tools)      # noqa: E731
    assert read("set_variable", name="age", value="007", reason="r") == {"name": "set_variable", "args": {"name": "age", "value": "007", "reason": "r"}}
    assert read("edit_scene", scene="2", text="1984", reason="r")["args"] == {"scene": 2, "text": "1984", "reason": "r"}
    assert read("set_setting", module="m", setting="s", value="12", reason="r")["args"]["value"] == "12"
    assert read("set_setting", module="m", setting="s", value="true", reason="r")["args"]["value"] is True
    actions = helper.Actions(1, lambda _e: None, settings=[{"module": "m", "name": "blocks", "type": "text"}, {"module": "m", "name": "steps", "type": "int"}])
    assert actions.check({"module": "m", "setting": "blocks", "value": "12"}) == (None, "12")
    assert actions.check({"module": "m", "setting": "steps", "value": "12"}) == (None, 12)


class Broken:
    """A model that changes one scene and then breaks, or breaks at once."""
    device, chat_template = "cpu", "tools <think></think> <tool_call></tool_call>"

    def __init__(self, works=0):
        self.tok, self.works, self.rounds = self, works, 0

    def get_vocab(self):
        return {}

    def serve(self, *a, **k):
        pass

    def sees(self):
        return False

    def stream(self, messages, **kw):
        self.rounds += 1
        if self.rounds > self.works:
            raise RuntimeError("CUDA out of memory")
        yield {"kind": "end", "calls": [{"name": "edit_scene", "args": {"scene": 1, "text": "x", "reason": "r"}}], "tps": 1}


@pytest.mark.parametrize("works", [0, 1])
def test_a_helper_request_whose_model_breaks_says_so_and_never_done(monkeypatch, works):
    monkeypatch.setattr(history, "save", lambda *a: None)
    model, warned = Broken(works), []
    monkeypatch.setattr(nodes, "ENGINE", model)
    monkeypatch.setattr(nodes.log, "warning", lambda source, text: warned.append(text))
    nodes.CONVOS.pop("broke", None)
    got = nodes.chat_reply("broke", "make scene 1 about owls", engine_model="m", helper={"scenes": 2, "sheet": "s"},
                           on_event=lambda ev: ev.get("kind") == "action_request" and threading.Timer(0.05, lambda: rules.decide(ev["id"], True)).start())
    assert not got["ok"] and not got["reply"] and "CUDA out of memory" in got["status"]
    assert model.rounds == works + 1 and len(warned) == 1 and "out of memory" in warned[0]
    assert [t["request"] for t in nodes.CONVOS["broke"]["turns"]] == ["make scene 1 about owls"] and "out of memory" in nodes.CONVOS["broke"]["turns"][0]["reply"]


@pytest.mark.parametrize("helper", [None, {"scenes": 1, "sheet": "s"}])
def test_a_stopped_chat_message_leaves_nothing_the_page_does_not_show(monkeypatch, helper):
    monkeypatch.setattr(history, "save", lambda *a: None)
    monkeypatch.setattr(nodes, "ENGINE", Broken())
    monkeypatch.setattr(nodes.en, "converse", lambda *a, **k: nodes.stop_chat("quiet") and ("half", "ok", [], [], ""))
    nodes.CONVOS.pop("quiet", None)
    assert nodes.chat_reply("quiet", "a long question", engine_model="m", helper=helper)["stopped"]
    assert len(nodes.CONVOS["quiet"]["turns"]) == (1 if helper else 0)


@pytest.mark.parametrize("blocks", [False, True])
def test_stop_on_the_first_card_brings_no_second_one(monkeypatch, blocks):
    monkeypatch.setattr(history, "save", lambda *a: None)

    class Tok:
        chat_template = "" if blocks else "tools <think></think> <tool_call></tool_call>"

        def get_vocab(self):
            return {}

    class Model:
        device, tok, rounds = "cpu", Tok(), 0

        def serve(self, *a, **k):
            pass

        def sees(self):
            return False

        def stream(self, messages, **kw):
            self.rounds += 1
            calls = [] if blocks else [{"name": "edit_scene", "args": {"scene": n, "text": "x", "reason": "r"}} for n in (1, 2)]
            if blocks:
                yield {"kind": "answer", "text": "".join('TOOL: edit_scene\n{"scene": %d, "text": "x", "reason": "r"}\nEND_TOOL\n' % n for n in (1, 2))}
            yield {"kind": "end", "calls": calls, "tps": 1}

    model, cards = Model(), []
    monkeypatch.setattr(nodes, "ENGINE", model)

    def on_event(ev):
        if ev.get("kind") == "action_request":
            cards.append(ev["summary"])
            threading.Timer(0.05, lambda: nodes.stop_chat("stops") if len(cards) == 1 else rules.decide(ev["id"], True)).start()
    nodes.CONVOS.pop("stops", None)
    got = nodes.chat_reply("stops", "rewrite both scenes", on_event=on_event, engine_model="m", helper={"scenes": 2, "sheet": "s"})
    assert got["stopped"] and len(cards) == 1 and model.rounds == 1
