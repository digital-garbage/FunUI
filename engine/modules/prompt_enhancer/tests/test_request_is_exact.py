"""The request holds what the fields hold, each thing once, plus the app's own fixed texts, and nothing else."""
import itertools
import json

import pytest

from engine.modules.prompt_enhancer import enhance as en, nodes

PIER, PINES, FOX = ({"name": "Harbour", "triggers": ["HARB"], "replacements": ["WOODENPIER"]},
                    {"name": "Forest", "triggers": ["FOR"], "replacements": ["TALLPINES", "BIRCHES", "BIRCHES"]},
                    {"name": "Fox", "triggers": ["FX"], "replacements": ["REDFOX"]})
BOOK = {"entries": [{"comment": "Mira", "content": "GREENEYES", "keys": ["mira"]}, {"comment": "Again", "content": "GREENEYES", "keys": ["mira"]}]}

# Everything the app writes into a rewrite request by itself.
APP = [en.REQUEST_RULE, "STANDING NOTES from the user (they always apply):\n- ", "PROMPT TO REWRITE:", "NEW REQUEST:", "ORIGINAL PROMPT:",
       "YOUR LATEST REWRITE:", "USER FEEDBACK (oldest first):\n- ", "Feedback on your earlier rewrite, apply it:\n- ",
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
    given = {"enabled": True, "instructions": "MYRULES", "revision_prompt": "MYREVISION", "turns_prompt": "MYTURNS", "conversation_prompt": "MYPLAIN",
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
    text = ask(Clip(), shortcuts=names, lorebooks=files, name_entries=labels)
    assert left_over(text, "MYRULES", "PAPERBOAT", "MYINTRO", "WOODENPIER", "TALLPINES", "BIRCHES", *(["Harbour", "Forest"] if labels else [])) == []


def test_lore_entries_with_the_same_text_go_out_once_without_their_names():
    assert left_over(ask(Clip(), lorebooks="book.json", name_entries=False), "MYRULES", "PAPERBOAT", "MYINTRO", "GREENEYES") == []


def test_every_mix_of_fields_sends_exactly_those_fields_once():
    comment = json.dumps([{"id": "1", "comment": "WARMER"}])
    for picks, notes, said, rating, own in itertools.product((True, False), repeat=5):
        kw = {"shortcuts": "Harbour", "lorebooks": "a.json"} if picks else {}
        kw.update({"notes": "NORAIN"} if notes else {}, **({"chat": comment} if said else {}), **({"pass_rating": True, "rating_line": "RATEDGOOD"} if rating else {"rating_line": "RATEDGOOD"}))
        kw.update({"scope": "own", "head": "PREFIX", "tail": "POSTFIX", "text": "PREFIX PAPERBOAT POSTFIX"} if own else {})
        want = ["MYRULES", "PAPERBOAT", *(["MYINTRO", "Harbour", "WOODENPIER", "Forest", "TALLPINES", "BIRCHES"] if picks else []), *(["NORAIN"] if notes else []),
                *(["WARMER"] if said else []), *(["RATEDGOOD"] if rating else []), *(["MYFIXED", "PREFIX", "POSTFIX"] if own else [])]
        assert left_over(ask(Clip(), **kw), *want, *(["MYREVISION"] if said else [])) == [], (picks, notes, said, rating, own)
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
            elif rating and picks:
                assert text.index("RATEDGOOD") < text.index("PAPERBOAT") < text.index("WOODENPIER")


@pytest.mark.parametrize("picture", [False, True])
def test_a_rating_whose_answer_is_too_far_back_still_goes_out_once(picture):
    clip = Clip()
    ask(clip, to_chat=True, conversation="c", scene="old", compact=False)
    for i in range(en.CONVO_TURNS):
        ask(clip, to_chat=True, conversation="c", scene=f"s{i}", compact=False)
    text = ask(clip, to_chat=True, conversation="c", scene="old", compact=False, pass_rating=True, rating_line="RATEDGOOD", rating_scene="old",
               shortcuts="Harbour", image=object() if picture else None)
    assert text.count("RATEDGOOD") == 1 and text.index("RATEDGOOD") < text.index("PAPERBOAT") < text.index("WOODENPIER")
    assert "ANSWER1 " not in text


def test_a_rating_whose_answer_was_summarised_still_goes_out_once(monkeypatch):
    clip = Clip()
    ask(clip, to_chat=True, conversation="c", scene="s1")
    monkeypatch.setattr(en, "compact", lambda *a, **k: "SHORTVERSION")
    text = ask(clip, to_chat=True, conversation="c", scene="s1", pass_rating=True, rating_line="RATEDGOOD", rating_scene="s1", shortcuts="Harbour", context_tokens=100)
    assert text.count("RATEDGOOD") == text.count("SHORTVERSION") == 1 and text.index("RATEDGOOD") < text.index("WOODENPIER")


def test_the_same_rating_words_on_an_older_answer_do_not_hide_a_new_rating():
    turns = [{"request": "a", "reply": "A1", "scene": "a"}, {"request": "b", "reply": "B1", "scene": "b", "rating": "RATEDGOOD", "rated_scene": "a"}]
    assert en.rating_shown(turns, 8, "b") and not en.rating_shown(turns, 8, "gone")
    assert not en.rating_shown([], 8, "a")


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
