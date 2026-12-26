"""The request holds what the fields hold, each thing once, plus the app's own fixed texts, and nothing else."""
import itertools
import json
from collections import deque

import pytest

from engine.modules.prompt_enhancer import enhance as en, nodes

PIER, PINES, FOX = ({"name": "Harbour", "triggers": ["HARB"], "replacements": ["WOODENPIER"]},
                    {"name": "Forest", "triggers": ["FOR"], "replacements": ["TALLPINES", "BIRCHES", "BIRCHES"]},
                    {"name": "Fox", "triggers": ["FX"], "replacements": ["REDFOX"]})
BOOK = {"entries": [{"comment": "Mira", "content": "GREENEYES", "keys": ["mira"]}, {"comment": "Again", "content": "GREENEYES", "keys": ["mira"]}]}

# Everything the app writes into a rewrite request by itself.
APP = [en.REQUEST_RULE, "STANDING NOTES from the user (they always apply):\n- ", "PROMPT TO REWRITE:", "NEW REQUEST:",
       "Feedback on your earlier rewrite, apply it:\n- ",
       "EARLIER IN THIS CONVERSATION (oldest first):", "User commented: ", "You: ", "[Shortcut] ", "Variant 1: ", "Variant 2: ", "[Lore] "]


class Clip:
    engine = tools = None

    def __init__(self):
        self.asked, self.parts = [], []

    def run(self, system, user, *, rounds=(), **kw):
        self.parts.append((system, rounds, user))
        self.asked.append("\n".join([system, *(x for turn in rounds for x in turn), user]))
        return f"ANSWER{len(self.asked)} sails on calm water", "ok"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    nodes.CONVOS.clear()
    monkeypatch.setattr(nodes, "LOCAL", {"sent": True, "shortcuts": [PIER, PINES, FOX], "files": {
        "a.json": {"shortcuts": [PIER, PINES]}, "copy of a.json": [PIER, PINES], "book.json": BOOK}})
    yield
    nodes.CONVOS.clear()


def ask(clip, **kw):
    given = {"enabled": True, "instructions": "MYRULES", "turns_prompt": "MYTURNS", "conversation_prompt": "MYPLAIN",
             "reference_intro": "MYINTRO", "fixed_prompt": "MYFIXED [[PROMPT_PREFIX]] [[PROMPT_POSTFIX]]", **kw}
    out, status = nodes.enhance_prompt(given.pop("text", "PAPERBOAT"), clip=clip, **given)
    assert "ANSWER" in out, status
    return clip.asked[-1]


def left_over(text, *expected):
    for part in expected:
        assert text.count(part) == 1, (part, text.count(part), text)
        text = text.replace(part, "")
    for part in sorted(APP, key=len, reverse=True):
        text = text.replace(part, "")
    return text.split()


@pytest.mark.parametrize("names,files", [("Harbour\nForest", ""), ("", "a.json"), ("Harbour\nForest", "a.json"), ("Harbour\nharbour\nForest", "a.json\ncopy of a.json\na.json")])
@pytest.mark.parametrize("labels", [True, False])
def test_every_entry_goes_out_once_however_often_it_is_picked(names, files, labels):
    text = ask(Clip(), text="PAPERBOAT HARB FOR", shortcuts=names, lorebooks=files, name_entries=labels)
    assert left_over(text, "MYRULES", "PAPERBOAT HARB FOR", "MYINTRO", "WOODENPIER", "TALLPINES", "BIRCHES", *(["Harbour", "Forest"] if labels else [])) == []


def test_lore_entries_with_the_same_text_go_out_once_without_their_names():
    assert left_over(ask(Clip(), text="PAPERBOAT mira", lorebooks="book.json", name_entries=False), "MYRULES", "PAPERBOAT mira", "MYINTRO", "GREENEYES") == []


def test_every_mix_of_fields_sends_exactly_those_fields_once():
    comment = json.dumps([{"id": "1", "comment": "WARMER"}])
    for picks, notes, said, rating, own in itertools.product((True, False), repeat=5):
        kw = {"shortcuts": "Harbour", "lorebooks": "a.json"} if picks else {}
        kw.update({"notes": "NORAIN"} if notes else {}, **({"chat": comment} if said else {}), **({"pass_rating": True, "rating_line": "RATEDGOOD"} if rating else {"rating_line": "RATEDGOOD"}))
        kw.update({"scope": "own", "head": "PREFIX", "tail": "POSTFIX", "text": "PREFIX PAPERBOAT POSTFIX"} if own else {})
        alone = ["MYRULES", "PAPERBOAT", *(["MYINTRO", "Harbour", "WOODENPIER"] if picks else []), *(["NORAIN"] if notes else []), *(["MYFIXED", "PREFIX", "POSTFIX"] if own else [])]
        want = [*alone, *(["WARMER"] if said else []), *(["RATEDGOOD"] if rating else [])]
        # without a conversation nothing that was said before goes along: no comment, no rating
        assert left_over(ask(Clip(), **kw), *alone) == [], (picks, notes, said, rating, own)
        # in a conversation: the first request, and one after an answer
        for later, picture in ((False, False), (True, False), (True, True)):
            nodes.CONVOS.clear()
            clip = Clip()
            if later:
                ask(clip, text="FIRSTONE", to_chat=True, conversation="c", scene="s1")
            text = ask(clip, **kw, to_chat=True, conversation="c", scene="s1", rating_scene="s1", image=object() if picture else None)
            more = ["ANSWER1 sails on calm water", "MYPLAIN" if picture else "MYTURNS"] if later else []
            assert left_over(text, *want, *more) == [], (picks, notes, said, rating, own, later, picture)
            if rating and later:
                assert "ANSWER1 sails on calm water\nRATEDGOOD" in text
            for ahead in [x for x, there in (("RATEDGOOD", rating), ("WARMER", said)) if there]:
                assert text.index(ahead) < text.index("PAPERBOAT") and (not picks or text.index("PAPERBOAT") < text.index("WOODENPIER"))


@pytest.mark.parametrize("picture", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_a_long_conversation_goes_out_whole(picture, compact):
    long = [f"BEGIN{i} " + "water " * 700 + f"END{i}" for i in range(30)]
    nodes.CONVOS["c"] = {"summary": "", "seen": set(), "turns": deque({"request": "OLDPROMPT", "reply": x, "scene": f"s{i}", "feedback": [f"SAID{i} " + "more " * 400 + f"DONE{i}"]} for i, x in enumerate(long))}
    clip = Clip()
    text = ask(clip, to_chat=True, conversation="c", scene="s0", compact=compact, context_tokens=1000000, pass_rating=True, rating_line="RATEDGOOD", rating_scene="s0", image=object() if picture else None)
    assert all(text.count(x) == 1 for x in long) and all(text.count(f"SAID{i} ") == text.count(f"DONE{i}\n") == 1 for i in range(30))
    assert text.count("END0\nRATEDGOOD") == text.count("RATEDGOOD") == 1 and "OLDPROMPT" not in text


def test_notes_and_macros_are_never_cut():
    notes = [f"NOTE{i} " + "x" * 300 for i in range(20)]
    nodes.CONVOS["c"] = {"summary": "", "seen": set(), "turns": deque([{"request": "a", "reply": "FIRST " + "y" * 4000 + " LAST"}])}
    text = ask(Clip(), to_chat=True, conversation="c", notes="\n".join(notes), instructions="MYRULES [[PREVIOUS_MODEL_OUTPUT]] MYEND")
    assert all(text.count(x) == 1 for x in notes) and "MYRULES FIRST " + "y" * 4000 + " LAST MYEND" in text


def test_the_answer_to_a_briefing_question_stands_right_after_the_prompt(monkeypatch):
    seen = []
    monkeypatch.setattr(nodes, "_briefed", lambda clip, text, *a, **kw: seen.append(kw["prompts"]["briefing_prompt"]) or "ATDUSK")
    text = ask(Clip(), briefing=True, briefing_prompt="MYBRIEFING", shortcuts="Harbour")
    assert seen == ["MYBRIEFING"] and "PAPERBOAT\n\nATDUSK\n\nMYINTRO" in text


def test_markup_is_plain_text_when_nothing_in_the_run_reads_it():
    text = ask(Clip(), text="PAPERBOAT (red:1.2) [a|b]", markup=False, marks_prompt="MYMARKS")
    assert "PAPERBOAT (red:1.2) [a|b]" in text and "MYMARKS" not in text and "{M1}" not in text


def test_every_picture_of_the_scene_is_shown_and_a_clip_among_them_is_left_out(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    from engine.modules.prompt_enhancer import server
    media = {}
    for n in range(1, 10):
        (tmp_path / str(n)).write_bytes(b"\0\0\0\x18ftypmp42 a clip") if n == 3 else Image.new("RGB", (8 + n, 8)).save(tmp_path / str(n), "PNG")
        media[f"reference_{n}"] = [{"sha256": str(n)}]
    run = SimpleNamespace(values={"media": media}, settings={}, ctx=SimpleNamespace(assets=SimpleNamespace(path=lambda sha: tmp_path / sha), stations=None))
    assert [p.shape[2] for p in server._pictures(run)] == [9, 10, 12, 13, 14, 15, 16, 17]
    run.values["media"] = {"reference_1": [{"sha256": "3"}]}
    assert server._pictures(run) is None
    run.values["media"] = {"reference_10": [{"sha256": "4"}], "reference_2": [{"sha256": "2"}], "source_image": [{"sha256": "1"}], "last_image": [{"sha256": "5"}]}
    widths = lambda: [p.shape[2] for p in server._pictures(run)]
    assert widths() == [9, 13, 10, 12]                                          # a model that makes pictures: the one to edit is its <Picture 1>, so all are shown
    media = run.values["media"]
    media["reference_10"][0]["carried"] = True                                   # the last frame of the scene before: last when it is wanted, else not shown
    assert widths() == [9, 13, 10]
    run.settings = {"last_frame": True}
    assert widths() == [9, 13, 10, 12]
    run.values["frames"] = 121                                                   # a clip: its references go before a first and a last frame
    assert widths() == [10, 12]
    run.settings = {}
    assert widths() == [10]
    del media["reference_2"]                                                     # the carried frame is no reference of this scene
    assert widths() == [9, 13]
    media["reference_1"] = [{"sha256": "3"}]                                     # nor is a clip a picture the model could be shown instead
    run.settings = {"last_frame": True}
    assert widths() == [9, 13, 12]
    run.settings, run.values["media"] = {}, {"last_image": [{"sha256": "5"}], "source_image": [{"sha256": "1"}],       # those it passes through, by their time
                                             "guide_1": [{"sha256": "4", "at": 3.0}], "guide_2": [{"sha256": "2", "at": 1.0}]}
    assert widths() == [9, 10, 12, 13]
    assert not server._reads_markup(run)
    run.ctx.stations = SimpleNamespace(steps=[("prepare", "prompt_markup", None, {})])
    assert server._reads_markup(run)


def test_a_rating_whose_answer_was_summarised_still_goes_out_once(monkeypatch):
    clip = Clip()
    ask(clip, to_chat=True, conversation="c", scene="s1")
    monkeypatch.setattr(en, "compact", lambda *a, **k: "SHORTVERSION")
    text = ask(clip, to_chat=True, conversation="c", scene="s1", pass_rating=True, rating_line="RATEDGOOD", rating_scene="s1", shortcuts="Harbour", context_tokens=100)
    assert text.count("RATEDGOOD") == text.count("SHORTVERSION") == 1 and text.index("RATEDGOOD") < text.index("WOODENPIER")


def test_the_same_rating_words_on_an_older_answer_do_not_hide_a_new_rating():
    turns = [{"request": "a", "reply": "A1", "scene": "a"}, {"request": "b", "reply": "B1", "scene": "b", "rating": "RATEDGOOD", "rated_scene": "a"}]
    assert en.rating_shown(turns, "b") and not en.rating_shown(turns, "gone")
    assert not en.rating_shown([], "a")


def test_a_macro_is_filled_in_every_prompt_field_and_nowhere_else(monkeypatch):
    clip = Clip()
    ask(clip, text="FIRSTONE", to_chat=True, conversation="c", scene="s1")
    monkeypatch.setattr(en, "compact", lambda *a, **k: "The person asked about [[CURRENT_PROMPT]]")
    text = ask(clip, to_chat=True, conversation="c", scene="s1", context_tokens=100, shortcuts="Harbour", reference_intro="MYINTRO is [[ASPECT_RATIO]]", aspect_ratio="16:9 landscape",
               pass_rating=True, rating_scene="s1", rating_line="Seen in [[VIDEO_LENGTH]]: liked", video_length="5 seconds", instructions="MYRULES")
    assert "MYINTRO is 16:9 landscape" in text and "Seen in 5 seconds: liked" in text
    assert "asked about [[CURRENT_PROMPT]]" in text and text.count("PAPERBOAT") == 1          # what the person or the model said stays as it was said


def test_the_briefing_question_is_asked_with_the_rules_filled_in(monkeypatch):
    seen = []
    monkeypatch.setattr(en, "briefing_question", lambda clip, text, **kw: seen.append(kw["system"]) or "")
    ask(Clip(), briefing=True, instructions="MYRULES for [[ASPECT_RATIO]]", aspect_ratio="1:1 square")
    assert seen == ["MYRULES for 1:1 square"]


@pytest.mark.parametrize("picture", [False, True])
def test_nothing_said_before_reaches_the_model_once_the_conversation_is_switched_off(picture):
    said = {"chat": json.dumps([{"id": "1", "comment": "WARMER", "rewrites": {"whole": "OLDREWRITE"}}]), "pass_rating": True, "rating_line": "RATEDGOOD", "rating_scene": "s1", "conversation": "c", "scene": "s1"}
    clip = Clip()
    ask(clip, text="FIRSTONE", to_chat=True, **said)
    nodes.CONVOS["c"]["summary"] = "OLDSUMMARY"
    macros = "MYRULES [[CONVERSATION]] [[PREVIOUS_MODEL_OUTPUT]] [[PREVIOUS_PROMPT]] [[LAST_USER_COMMENT]] [[COMMENTS_HISTORY]] [[RATING]] [[LAST_RATING]] [[CONVERSATION_SUMMARY]]"
    text = ask(clip, instructions=macros, to_chat=False, image=object() if picture else None, **said)
    assert not [x for x in ("ANSWER1", "FIRSTONE", "WARMER", "OLDREWRITE", "RATEDGOOD", "OLDSUMMARY", "MYTURNS", "MYPLAIN") if x in text], text
    assert clip.parts[-1][1] == () and len(nodes.CONVOS["c"]["turns"]) == 1          # and the conversation itself is left as it was


def test_a_model_that_makes_pictures_gets_the_picture_instructions():
    import importlib
    from types import SimpleNamespace

    from engine.modules.prompt_enhancer import enhance, server
    from shared.contract import read_model, validate_model

    def model(family):
        name = f"engine.models.{family}"
        return validate_model(read_model(importlib.import_module(name)), source=name)

    def run(family, media):
        return SimpleNamespace(ctx=SimpleNamespace(model=model(family)), values={"media": media})

    start, reference, sound = {"source_image": [{"sha256": "a"}]}, {"reference_0": [{"sha256": "b"}]}, {"source_image": []}
    assert [server._kind(run("h3", start)), server._kind(run("sd15", {})), server._kind(run("sd15", start))] == ["video", "new", "new"]
    assert [server._kind(run("h3_image", m)) for m in ({}, sound, start, reference)] == ["new", "new", "edit", "edit"]
    assert enhance.styles("video")["default"] == enhance.SYSTEM_PROMPT and enhance.styles("new")["default"] == enhance.PICTURE_PROMPT
    assert "not at rest.\n\nOutput:" in enhance.styles("new")["dynamic"] and "not at rest" not in enhance.PICTURE_PROMPT
    assert set(enhance.styles("edit").values()) == {enhance.EDIT_PICTURE_PROMPT}
