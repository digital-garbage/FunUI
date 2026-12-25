"""The prompt enhancer's logic: what the model is asked, and how its answer is
cleaned. Pure text in, text out -- the node (nodes.py) only wires a CLIP to it.

Every failure path returns the ORIGINAL prompt. An enhancer that empties the
prompt would render a blank video and blame the model.
"""

from __future__ import annotations

import json
import re

from core import log, shortcuts as shortcuts_mod

SYSTEM_PROMPT = """You expand short video prompts into detailed ones for a text-to-video model.

Rules:
- Keep every element the user asked for. Never drop, replace or contradict one.
- Add concrete visual detail where the prompt is vague: lighting, materials, textures, clothing, setting, time of day.
- Describe motion in the present progressive ("is walking", "is turning").
- Add a matching soundscape: ambient sound, and any sound the described actions would make.
- If the user quoted speech, reproduce it exactly. Never invent speech that was not asked for.
- Do not invent camera moves or scene cuts unless the user asked for them.
- Do not add characters the user did not mention.

Output: one paragraph of plain prose. No preamble, no headings, no markdown, no quotes around the whole answer. Output only the prompt itself."""

DYNAMIC_PROMPT = """You expand short video prompts into detailed, DYNAMIC ones for a text-to-video model.

Rules:
- Keep every element the user asked for. Never drop, replace or contradict one.
- Every shot gets at least one concrete action beat of its subject: a verb with intensity, speed or direction ("lunges forward", "spins on one heel", "slams the door shut"), not a state ("stands", "sits", "looks", "holds", "wears", "is").
- Show a change over time inside the shot: something starts, builds, peaks or ends.
- Add physically specific secondary motion where it fits: hair, cloth, water, dust, smoke, leaves, light.
- Write all motion in the present progressive ("is sprinting", "is turning").
- Add concrete visual detail where the prompt is vague: lighting, materials, setting, time of day.
- Add a matching soundscape: ambient sound, and any sound the described actions would make.
- If the user quoted speech, reproduce it exactly. Never invent speech that was not asked for.
- Do not invent camera moves or scene cuts unless the user asked for them.
- Do not add characters the user did not mention.

Output: one paragraph of plain prose. No preamble, no headings, no markdown, no quotes around the whole answer. Output only the prompt itself."""

PICTURE_PROMPT = """You expand short picture prompts into detailed ones for a text-to-image model.

Rules:
- Keep every element the user asked for. Never drop, replace or contradict one.
- The result is one still picture: describe a single moment. No motion over time, no sound, no scene cuts.
- Add concrete visual detail where the prompt is vague: lighting, materials, textures, clothing, setting, time of day, framing.
- If the user asked for written words in the picture, reproduce them exactly. Never add words that were not asked for.
- Do not add characters the user did not mention.

Output: one paragraph of plain prose. No preamble, no headings, no markdown, no quotes around the whole answer. Output only the prompt itself."""

DYNAMIC_PICTURE_PROMPT = PICTURE_PROMPT.replace("\n\nOutput:", "\n- Catch the subject in the middle of an action, not at rest.\n\nOutput:")

EDIT_PICTURE_PROMPT = """You turn a short request into a clear instruction for a model that edits a picture.

Rules:
- Keep every change the user asked for. Never drop, replace or contradict one, and never add a change that was not asked for.
- Say what changes, where in the picture, and how it should look: colour, material, light, size.
- Say that everything else stays as it is.
- Keep names such as "Picture 1" exactly as written.
- No motion, no sound, no scene cuts.

Output: one short paragraph of plain prose. No preamble, no headings, no markdown, no quotes around the whole answer. Output only the instruction itself."""

#: what the Style choice selects; "default" must stay SYSTEM_PROMPT so an old workflow rewrites as before
STYLES = {"default": SYSTEM_PROMPT, "dynamic": DYNAMIC_PROMPT}
REQUEST_RULE = "The text under PROMPT TO REWRITE is the request: rewrite it. Whatever stands around it (a rating, comments, an answer from the user, a dictionary of entries) is reference for you, not part of the prompt."
FIXED_RULE = ("The prompt you rewrite is only the middle of a longer one. Fixed text before it: [[PROMPT_PREFIX]]\nFixed text after it: [[PROMPT_POSTFIX]]\n"
              "That text is added around your answer afterwards and stays exactly as it is. Use it only to understand the whole prompt: never repeat it, "
              "and write what you add so it reads well between the two.")
SELF_EDIT_RULE = ("A request to change how you answer or rewrite is a change to your own rules: call edit_prompt for it and do not write REMEMBER (REMEMBER is only for what the person wants in every prompt). "
                  "You can read and change your own rules, the system prompts that tell you how to work. They are:\n[[RULES_SHEET]]\n"
                  "Use read_prompt to see one in full. Use edit_prompt when the user asks you to change how you behave, and also when you notice a rule that should change (the user repeats the same correction, a rule keeps failing, a preference is clearly for every prompt and not just this one): "
                  "send the whole new text of that rule and one sentence why. The user sees the change and may refuse it; after a refusal, do not propose the same change again. "
                  "Say in your answer what you changed or proposed. If you cannot call tools, or would otherwise only describe the change in words, write it at the very end of your answer "
                  "as a block instead, for example:\nEDIT_RULE: chat_prompt\n<the whole new text>\nEND_EDIT_RULE")
EDIT_TEXT_RULE = ("You can change your own rules, the system prompts that tell you how to work. They are:\n[[RULES_SHEET]]\n"
                  "A request to change how you answer or rewrite is a change to your own rules, not a note: do not write REMEMBER for it. Propose a change when the user asks, and also when you notice a rule that should change (the same correction again, a rule that keeps failing, a preference that is for every prompt). To change a rule, write at the very end of your answer "
                  "a block of exactly three parts, for example:\nEDIT_RULE: chat_prompt\n<the whole new text of that rule>\nEND_EDIT_RULE\n The user sees the change and may refuse it; after a refusal, "
                  "do not propose the same change again. Say in your answer what you proposed.")
REFINE_RULE = ("You are checking your own rewrite of a prompt against the rules you were given. First write one short paragraph on what is weak or missing in the rewrite "
               "(details the original asked for that got lost, parts that ignore a rule, wording that is vague or repeats). Then write FINAL: and, on the next lines, only the improved rewrite, "
               "following the same rules. If the rewrite is already right, repeat it after FINAL: unchanged.")
MARKS_RULE = ("Tokens like {M1}, {M2} stand for fixed markup. Copy every one into your answer exactly as written, "
              "once each, next to the words it belongs to. Never explain them or change them.")

BARE_INTRO = ("Scene and action user dictionary. Use it only as reference to adapt your output to the user's request. "
              "Do not output any dictionary entry verbatim, always rewrite.")
REFERENCE_INTRO = (BARE_INTRO + "\nENTRY NAMES NEVER TRIGGER THEIR SCENES AUTOMATICALLY: DO NOT OUTPUT THEM, "
                   "nor their labels or trigger words, nor the words \"shortcut\" or \"reference\".")

CONVO_SYSTEM = """CONVERSATION: ongoing chat. Above: your earlier answers, each with the user's rating and comments, oldest first. Last: the NEW REQUEST.
- Rewrite only the NEW REQUEST, even if it repeats an earlier one (another scene, or a redo). Never say no prompt was given.
- Earlier turns are history. Use the ratings and comments on them to correct yourself. Keep the characters, setting, style and tone they established unless the new request changes them.
- "User responded with:" lines are only chat messages: they ask for no rewrite.
- Never repeat an earlier answer word for word, and never quote or mention the earlier turns.
Output only the rewritten prompt, nothing else."""
COMPACT_SYSTEM = """You are writing a summary of conversation between a user and a large language model that enhances user prompts according to given set of rules.

Your summary must include:

* User's notes, messages and commentary; compact and concise while preserving the full meaning;
* Summary of model's outputs (rewritten prompts) and their ratings; compact and concise while preserving the full meaning.


Do not continue the conversation. Do not output any information that is non-essential for the summary (e.g. model's own thoughts).

Your final answer is only a summary for the large language model to read."""
COMPACT_HELPER_SYSTEM = """You are writing a summary of a conversation between a user and an assistant that controls a video project for them: it changes project settings, scenes and prompts with tools, and each change needs the user's approval.

Your summary must include:

* What the user asked for, their preferences and corrections, and any rules they gave; compact and concise while preserving the full meaning;
* What the assistant did or proposed (changes made, changes refused, tools used, results) and what is still open or unfinished; compact and concise while preserving the full meaning.


Do not continue the conversation and do not carry out any request in it. Do not output anything non-essential for the summary (e.g. the assistant's own thoughts).

Your final answer is only a summary for the assistant to read."""
COMPACT_ASK = "Write the summary of the conversation above."
COMPACT_TOKENS = 3000  # longest summary the model may write, its reasoning included
COMPACT_AT = 0.8             # compact once a request would fill this share of the context window
DEFAULT_WINDOW = 32768       # the working window when the model does not say or reports more, and nothing is set
CONVO_KEEP = 200             # turns a conversation holds in memory; every one of them is sent
CONVO_NATIVE_SYSTEM = """CONVERSATION: ongoing chat. The earlier turns are above, each answer followed by the user's rating and comments. The last message, starting with NEW REQUEST:, is the new request.
- Rewrite only the new request, even if it repeats an earlier one (another scene, or a redo). Never say no prompt was given.
- Earlier turns are history. Use the ratings and comments on them to correct yourself. Keep the characters, setting, style and tone they established unless the new request changes them.
- "User responded with:" lines are only chat messages: they ask for no rewrite.
- Never repeat an earlier answer word for word, and never quote or mention the earlier turns.
Output only the rewritten prompt, nothing else."""
CHAT_REPLY_SYSTEM = """CHAT: you are helping a person write prompts for a text-to-video model, in a live conversation about the prompts you rewrite for them.
The person is only chatting with you here: do not enhance or rewrite anything. React to the message and acknowledge it, answer directly and briefly (one to four sentences, plain text), and correct your notes if it calls for that. You may suggest wording, but never output a full rewritten prompt unless asked: rewrites happen later, when the person generates, and any comments they leave are applied then.
Earlier turns are history: they were already answered, so answer only the newest message and never repeat or redo an earlier answer. Stay consistent with the earlier turns. Do not use markdown or headings."""
NOTES_RULE = """NOTES: the person keeps standing notes that apply to every rewrite. When they state a lasting preference or correction, add it on a line of its own at the very end of your answer as "REMEMBER: <short instruction>". To drop a note that no longer applies, write "FORGET: <its number>". Never mention these lines in your answer. Do not note one-off requests."""
PROMPT_FIELDS = {"request_prompt": "REQUEST_RULE", "chat_prompt": "CHAT_REPLY_SYSTEM", "notes_prompt": "NOTES_RULE", "compact_prompt": "COMPACT_SYSTEM",
                 "conversation_prompt": "CONVO_SYSTEM", "turns_prompt": "CONVO_NATIVE_SYSTEM", "marks_prompt": "MARKS_RULE", "fixed_prompt": "FIXED_RULE", "edit_prompt": "SELF_EDIT_RULE", "edit_text_prompt": "EDIT_TEXT_RULE", "refine_prompt": "REFINE_RULE",
                 "briefing_prompt": "QUESTION_SYSTEM", "helper_prompt": "HELPER_RULE", "helper_text_prompt": "TEXT_RULE", "helper_compact_prompt": "COMPACT_HELPER_SYSTEM"}      # node input -> the built-in text an empty one means


def kind_of(outputs, traits, has_picture) -> str:
    """What a run makes, for the built-in instructions: "video", a "new" picture, or an "edit" of one. `outputs` and `traits`: the
    model's own; `has_picture`: the job gives it a picture to start from."""
    if "picture" not in outputs or "video" in outputs:
        return "video"
    return "edit" if has_picture and "start_picture" in traits else "new"


def styles(kind="video") -> dict:
    """{style: built-in instructions} for that kind of run. Editing a picture has one text whatever the style."""
    if kind == "edit":
        return {name: EDIT_PICTURE_PROMPT for name in STYLES}
    return {"default": PICTURE_PROMPT, "dynamic": DYNAMIC_PICTURE_PROMPT} if kind == "new" else STYLES


def defaults() -> dict:
    """What each empty system prompt field means, by the node input's name."""
    from . import briefing, helper
    texts = {**globals(), "QUESTION_SYSTEM": briefing.QUESTION_SYSTEM, "HELPER_RULE": helper.HELPER_RULE, "TEXT_RULE": helper.TEXT_RULE}
    return {k: texts[v] for k, v in PROMPT_FIELDS.items()}


def pick(prompts, field) -> str:
    """The person's own text for a system prompt field, or the built-in one while it is empty."""
    return str((prompts or {}).get(field) or "").strip() or defaults()[field]


CHAT_LABELS = ("ORIGINAL PROMPT:", "YOUR LATEST REWRITE:", "USER FEEDBACK", "EARLIER IN THIS CONVERSATION", "NEW REQUEST:")
CHARS_PER_TOKEN = 4          # turns the user's TOKEN limit into a character bound
REPEAT_LIMIT = 3             # how often a sentence may repeat before it is a stuck model

# Filler that says nothing about which shortcut a prompt means.
_STOPWORDS = frozenset("""
the and with from into onto over under for but not are was were been being has have had
its his her hers their theirs them they she him you your yours our ours this that these
those there here then than very just only also some any all each every both few more most
other such own same too can will would could should may might must does did doing done
while when where which who whom whose what why how about above after again against
before below between during out off once further through until upon via per
""".split())


def vocab(text) -> set[str]:
    """Meaningful words (letters only, 3+ long, not filler), lowercased."""
    return {w for w in re.findall(r"[^\W\d_]{3,}", str(text or "").lower()) if w not in _STOPWORDS}


# --- reference ---------------------------------------------------------------

def sources(shortcut_names=None, paths=None, say=None, library=None, loaded=None) -> list[list[dict]]:
    """Reference groups: the picked shortcuts as one group, then one per file (a
    SillyTavern lorebook with `entries`, or a FunUI shortcuts file). Entry:
    {block, words|keys, vocab, whole, constant, picked}. A missing shortcut or an unreadable
    file is skipped and said so -- through `say` when given. `library` (shortcut dicts) and `loaded` ({path: parsed file}) are what
    the person's own computer sent with the run: a backend elsewhere has neither their shortcuts nor their files."""
    say = say or (lambda m: log.warning("FunUI Prompt enhancer", m))

    def sc_entry(sc):
        reps = list(dict.fromkeys(r for r in sc.replacements if r.strip()))
        lines = [f"[Shortcut] {sc.name}"]
        lines += reps if len(reps) == 1 else [f"Variant {i + 1}: {r}" for i, r in enumerate(reps)]
        # triggers are expanded away by now, so the content counts as a mention too
        return {"block": "\n".join(lines), "bare": "\n".join(lines[1:]), "words": [sc.name, *sc.triggers, *reps],
                "vocab": vocab(" ".join([sc.name, *reps]))}

    groups = []
    library = {s.name.lower(): s for s in ([shortcuts_mod.Shortcut.from_dict(d) for d in library] if library is not None else shortcuts_mod.listing())}
    picked = []
    for name in (n.strip() for n in (shortcut_names or [])):
        if not name:
            continue
        if name.lower() in library:
            picked.append({**sc_entry(library[name.lower()]), "picked": True})
        else:
            say(f"reference shortcut {name!r} is not in the library; skipped")
    if picked:
        groups.append(picked)
    for path in (str(p).strip() for p in (paths or [])):
        if not path:
            continue
        try:
            if loaded is not None and path in loaded:
                data = loaded[path]
            else:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            if isinstance(data, list):                  # FunUI's own shortcuts.json is a plain list of shortcuts
                data = {"shortcuts": data}
            if not isinstance(data, dict):
                raise ValueError("not a lorebook or shortcuts file")
        except (OSError, ValueError) as exc:
            say(f"reference file {path} skipped: {exc}")
            continue
        if "shortcuts" in data:
            raw = data["shortcuts"]
            raw = list(raw.values()) if isinstance(raw, dict) else raw
            items = [shortcuts_mod.Shortcut.from_dict(r) for r in raw if isinstance(r, dict)]
            groups.append([sc_entry(s) for s in items if s.triggers and s.enabled])
            continue
        entries = data.get("entries", [])
        entries = list(entries.values()) if isinstance(entries, dict) else entries
        entries = sorted((e for e in entries if isinstance(e, dict) and str(e.get("content") or "").strip()),
                         key=lambda e: e.get("insertion_order", e.get("order", 0)) or 0)
        groups.append([{"block": f"[Lore] {e.get('comment') or e.get('name') or 'entry'}\n"
                                 f"{str(e['content']).strip()}", "bare": str(e["content"]).strip(),
                        "keys": e.get("keys", e.get("key", [])),
                        "whole": e.get("matchWholeWords") is not False,   # ST's default is whole words
                        "constant": bool(e.get("constant"))} for e in entries])
    return [g for g in groups if g]


def reference(text, groups, intro="", names=True) -> str:
    """Appended after the prompt the model rewrites: every shortcut picked by name, and of a file the entries the prompt
    mentions (none when it mentions none). The same entry from two places is sent once. A file's shortcuts are mentioned by name,
    trigger, content or any meaningful word of those; lore by its keywords, a constant entry joining any match."""
    low = str(text or "").lower()

    def said(word, whole=True, lore=False):
        word = str(word).strip()
        if not word:
            return False
        if lore and len(word) > 2 and word.startswith("/") and word.endswith("/"):
            try:
                return re.search(word[1:-1], text or "", re.IGNORECASE) is not None
            except re.error:
                return False
        if not whole:
            return word.lower() in low
        return re.search(r"(?<!\w)" + re.escape(word.lower()) + r"(?!\w)", low) is not None

    typed = vocab(low)

    def mentioned(e):
        if e.get("vocab") and typed & e["vocab"]:
            return True
        if "keys" in e:
            keys = e["keys"].split(",") if isinstance(e["keys"], str) else e["keys"]
            return any(said(k, e.get("whole", True), lore=True) for k in keys or [])
        return any(said(w) for w in e["words"])

    blocks = []
    for group in groups or []:
        hit = [e for e in group if e.get("picked") or mentioned(e)]
        if hit:
            hit = [e for e in group if e.get("constant") or e in hit]
        blocks += [e["block"] if names else e.get("bare", e["block"]) for e in hit]
    blocks = list(dict.fromkeys(blocks))                  # picked by name and in a file, or in two files: the model gets an entry once
    if not blocks:
        return ""
    return "\n\n" + (str(intro or "").strip() or (REFERENCE_INTRO if names else BARE_INTRO)) + "\n\n" + "\n\n".join(blocks)


# --- chat --------------------------------------------------------------------

def _rating_of(kept, i, pending, pending_scene) -> str:
    """The rating line that is about answer `i`: it came with the next request that names this answer's scene (or, with no scene
    named, with the next request), or it is `pending`, the one that comes with this request."""
    scene = str(kept[i].get("scene") or "")
    if pending_scene and scene and scene == str(pending_scene) and not any(str(n.get("scene") or "") == scene for n in kept[i + 1:] if n.get("kind") != "chat"):
        return str(pending or "").strip()            # the newest rating of the latest answer of the scene wins over an older one
    found = ""
    for n in kept[i + 1:]:
        if n.get("kind") == "chat":
            continue
        said = str(n.get("rated_scene") or "")
        if not said and (n.get("rating") or not n.get("scene")):      # a rating with no scene named, or from before scenes were named: the answer right before
            return str(n.get("rating") or "").strip()
        if scene and said == scene:
            found = str(n.get("rating") or "").strip()        # the newest one up to the scene's next answer wins
        if scene and str(n.get("scene") or "") == scene:      # a newer answer of the same scene stands for it from here on
            return found
    if found:
        return found
    if pending_scene:
        return str(pending or "").strip() if scene and scene == str(pending_scene) else ""
    return str(pending or "").strip() if not any(n.get("kind") != "chat" for n in kept[i + 1:]) else ""


def shown_turns(turns, pending="", pending_scene="") -> list:
    """-> [(user part, model part)] for the earlier turns, oldest first. The model is shown ITS OWN outputs, never the person's earlier
    prompts: the model part of a rewrite turn is its output with the person's rating of it after it (the rating line that came with the
    NEXT request, or `pending`, the one that comes with this request), and the person's part is only what they said about the answer
    before ("User commented: ...") and empty when there was none. A chat turn is "User responded with: <message>" and the answer."""
    kept = [t for t in (turns or []) if isinstance(t, dict) and str(t.get("request") or "").strip() and str(t.get("reply") or "").strip()]
    out = []
    for i, t in enumerate(kept):
        answer = str(t["reply"]).strip()
        if t.get("kind") == "chat":
            out.append((f"User responded with: {str(t['request']).strip()}", answer))
            continue
        line = _rating_of(kept, i, pending, pending_scene)
        said = " | ".join(str(c).strip() for c in (t.get("feedback") or ()) if str(c).strip())
        out.append((f"User commented: {said}" if said else "", answer + (f"\n{line}" if line else "")))
    return out


def convo_block(turns, summary="", pending="", pending_scene="") -> str:
    """The earlier turns of a conversation, whole, as the first part of the message (oldest first), after the
    summary of the turns that were compacted."""
    rows = shown_turns(turns, pending, pending_scene)
    summary = str(summary or "").strip()
    if not rows and not summary:
        return ""
    head = f"SUMMARY OF THE CONVERSATION SO FAR:\n{summary}\n\n" if summary else ""
    body = ("EARLIER IN THIS CONVERSATION (oldest first):\n" + "\n".join((f"{a}\n" if a else "") + f"You: {r}" for a, r in rows) + "\n\n") if rows else ""
    return head + body + "NEW REQUEST:\n"


def rating_targets(turns) -> dict:
    """{index of a turn: index of the earlier turn its rating is about}. A rating that names a scene is about that scene's latest answer
    before it; one that names none is about the answer right before."""
    out, last = {}, []
    for i, t in enumerate(turns):
        if isinstance(t, dict) and t.get("kind") != "chat":
            if t.get("rating") and last:
                said = str(t.get("rated_scene") or "")
                j = next((j for j in reversed(last) if str(turns[j].get("scene") or "") == said), None) if said else last[-1]
                if j is not None:                                  # the scene it names may be gone (folded into a summary): then there is no answer to put it beside
                    out[i] = j
            last.append(i)
    return out


def compact_turn(t, aside=(), helper=False) -> str:
    """One turn of the transcript for the note-taker, each part labelled. The person's prompts are never in it: only the writer's answers
    and what the person said about them (chat messages, comments, ratings). `aside`: ratings of this answer that came with later requests."""
    cut = lambda x: str(x).strip()      # noqa: E731
    if t.get("kind") == "chat":
        return f"[Chat] User's message: {cut(t['request'])}\n{'Assistant' if helper else 'Model'}'s reply: {cut(t['reply'])}"
    rows = []
    if t.get("feedback"):
        rows.append("User's commentary on the earlier output: " + cut(" | ".join(t["feedback"])))
    if t.get("rating") and t.get("rating_here", True):
        rows.append("User's rating of the earlier output: " + cut(t["rating"]))
    rows.append(f"Model's output (rewritten prompt): {cut(t['reply'])}")
    rows.extend("User's rating of that output: " + cut(r) for r in aside)
    return "\n".join(rows)


def transcript(turns, helper=False) -> str:
    """The turns for the note-taker. A rating goes beside the answer it is about: right before the next answer when that is the answer
    it rates, otherwise after the answer it names."""
    turns = [t for t in turns if isinstance(t, dict)]
    targets = rating_targets(turns)
    prior = {i: max((j for j in range(i) if turns[j].get("kind") != "chat"), default=None) for i in targets}
    away = {i for i, j in targets.items() if j != prior[i]}
    aside = {}
    for i in away:
        aside.setdefault(targets[i], []).append(turns[i]["rating"])
    return "\n\n".join(compact_turn({**t, "rating_here": (i in targets and i not in away) or not any(u.get("kind") != "chat" for u in turns[:i])}, aside.get(i, ()), helper) for i, t in enumerate(turns))


def compact(clip, summary, turns, prompts=None, macros=None, helper=False, **sampling):
    """-> new notes text of the old notes plus these turns, or "" when the model could not write them."""
    text = (f"EARLIER SUMMARY:\n{summary}\n\n" if summary else "") + "CONVERSATION:\n" + transcript(turns, helper) + "\n\n" + COMPACT_ASK
    # A repetition penalty would punish the notes for using the words they are about.
    own = {"max_length": COMPACT_TOKENS, "do_sample": True, "thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.05,
           "repetition_penalty": 1.0, "presence_penalty": 0.0, "seed": 0}
    raw, _ = generate(clip, expand_macros(pick(prompts, "helper_compact_prompt" if helper else "compact_prompt"), macros), text, **{**sampling, **own, "image": None})
    return clean(raw)


def briefing_question(clip, text, *, system="", reference_text="", notes="", earlier=(), prompts=None, macros=None, **sampling) -> str:
    """The one question the model would like answered before it rewrites `text` ("" when it needs none or could not say)."""
    from . import briefing
    body = "\n\n".join(x for x in (f"INSTRUCTIONS:\n{system}" if system else "", f"REFERENCE:\n{reference_text}" if reference_text else "",
                                    f"NOTES:\n{notes}" if str(notes or "").strip() else "",
                                    ("ALREADY ASKED IN THIS RUN (do not ask these again):\n" + "\n".join(f"- {q} -> {a or '(no answer)'}" for q, a in earlier)) if earlier else "", f"PROMPT TO REWRITE:\n{text}") if x)
    plain = {"max_length": 160, "do_sample": False, "thinking": False, "repetition_penalty": 1.0}
    raw, _ = generate(clip, expand_macros(pick(prompts, "briefing_prompt"), macros), body, **{**sampling, **plain})
    return briefing.clean(raw)


def cut_chat_echo(text) -> str:
    """A model that treats the conversation as more prompt text repeats its labels:
    a leading label is removed, and everything from the first later label is cut. A label is
    the capitalised heading at the start of a line, so the same words inside a sentence
    ("as we said earlier in this conversation") are left alone."""
    text = str(text or "").strip()
    labels = "|".join(re.escape(l.rstrip(":")) for l in CHAT_LABELS)
    text = re.sub(rf"^\s*(?:{labels})[^:\n]*:\s*", "", text)
    hit = re.search(rf"(?m)^[ \t>*_#-]*(?:{labels})\b", text)
    return (text[:hit.start()] if hit else text).strip()


# --- cleaning ----------------------------------------------------------------

def extract_thinking(raw) -> str:
    """`<think>...</think>` (also an unterminated one), or everything before a lone
    `</think>` when the template opened the block itself."""
    text = str(raw or "")
    parts = re.findall(r"(?is)<think>(.*?)(?:</think>|$)", text)
    if not parts and "</think>" in text.lower():
        parts = [re.split(r"(?i)</think>", text, maxsplit=1)[0]]
    return "\n\n".join(p.strip() for p in parts if p.strip())


def without_thinking(raw) -> str:
    """An answer without its thought. Whatever reads an answer for something to act on (notes, a question, blocks) reads this, never the thought."""
    return re.sub(r"(?is)<think>.*", "", re.sub(r"(?is).*?</think>", "", str(raw or "")))


def _quoted_whole(text) -> bool:
    """Whether the quotes at both ends hold the whole text, and are not the first and the last of two spoken lines."""
    if len(text) < 2 or text[0] not in "\"'\u201c" or text[-1] not in "\"'\u201d":
        return False
    close = "\u201d" if text[0] == "\u201c" else text[0]
    inner = text[1:-1]
    first = next((m.start() for m in re.finditer(re.escape(close), inner) if not (close == "'" and inner[m.start() + 1:m.start() + 2].isalnum())), -1)      # an apostrophe inside a word is no quote
    return first < 0 or (close != "\u201d" and not inner[:first].rstrip("\\")[-1:].strip())          # the next one opens (a space before it): the outer pair is around everything


def clean(raw, notes=True) -> str:
    """Strip what a chat model wraps around a prompt it was asked to output bare:
    thinking traces, code fences, "Here is..." preambles, whole-answer quotes.
    Quotes INSIDE the prompt survive -- speech is quoted on purpose."""
    text = without_thinking(raw)
    text = re.sub(r"```[a-zA-Z]*\n?", "", text).replace("```", "")
    text = re.sub(r"(?i)^[\s*_#]*(here(?:'s| is)[^:\n]*:|(?:final |rewritten |new |revised )?(?:output|prompt|rewrite|result)\s*:)[\s*_]*", "", text.strip())
    if notes:
        text = re.sub(r"(?is)\n\s*\n[\s*_(\[-]*(?:notes?|explanation|changes made|what i changed|reasoning)\s*[:)\]*].*$", "", text)         # a closing note about what was done is not part of the prompt
    text = text.strip().strip("`").strip()
    if _quoted_whole(text):
        text = text[1:-1].strip()
    return text.strip()


def trim_runaway(text, max_length=None):
    """Cut a prompt that never ended -- by REPETITION first, length second. A model
    with no trained decoder head may never emit a stop token. Length alone cannot tell
    "long and detailed" from "stuck", so what is detected is a sentence repeating; the
    length bound comes from the user's own token limit. Cuts land on a sentence."""
    text = str(text or "").strip()
    if not text:
        return text, False
    sentences = re.split(r"(?<=[.!?])\s+", text)
    seen: dict[str, int] = {}
    for i, s in enumerate(sentences):
        key = " ".join(s.lower().split())
        if len(key) < 12:
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= REPEAT_LIMIT:
            kept = " ".join(sentences[:i]).strip()
            if kept:
                return kept, "repeat"
    if not max_length:
        return text, False
    cap = max(64, int(max_length) * CHARS_PER_TOKEN)
    if len(text) <= cap:
        return text, False
    head = text[:cap]
    cut = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if cut > cap // 4:
        return head[:cut + 1].strip(), "length"
    return head.rsplit(" ", 1)[0].strip(), "length"


# --- generation --------------------------------------------------------------

def generate(clip, system, user, *, seed=None, rounds=(), image=None, thinking=False, max_length=400,
             temperature=0.7, top_p=0.92, top_k=50, min_p=0.05, repetition_penalty=1.3,
             presence_penalty=0.0, do_sample=True):
    """(raw text, status), from the engine: `rounds` are the earlier (user, model) turns, sent as turns of their own."""
    if clip is None:
        return "", "unavailable: no model is loaded"
    return clip.run(system, user, rounds=rounds, image=image, thinking=thinking, max_length=max(32, int(max_length)) if max_length else 0, temperature=temperature,
                    top_p=top_p, top_k=top_k, min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, do_sample=do_sample, seed=seed)


def rating_shown(turns, scene="") -> bool:
    """Whether the rating that comes with this request stands beside an answer in the turns that are sent."""
    return any("\0" in answer for _, answer in shown_turns(turns, "\0", scene))


def enhance(clip, text, *, system="", reference_text="", style="default", feedback="", answer="", rating="", history="", convo=None, notes="", prompts=None, macros=None, refine=0, **sampling):
    """-> (text, status, info). On any failure the ORIGINAL text comes back. The request in order: `rating` and comments
    (`feedback`), the prompt, `answer` (to a briefing question), the reference."""
    original = str(text or "").strip()
    info = {"before": original, "after": original, "thinking": "", "sent": "", "ok": False}
    if not original:
        return text, "skipped: the prompt is empty", info
    system = str(system or "").strip() or STYLES.get(style, SYSTEM_PROMPT)       # typed instructions win over the style
    system += notes_system(notes)
    feedback, answer, reference_text = (str(x or "") for x in (feedback, answer, reference_text))
    user = original + ("\n\n" + answer.strip() if answer.strip() else "") + reference_text
    fixed = any(str((macros or {}).get(k) or "").strip() not in ("", "(none)") for k in ("PROMPT_PREFIX", "PROMPT_POSTFIX"))       # a prefix or postfix is told in the system turn
    ahead = [x.strip() for x in (str(rating or ""), feedback) if x.strip()]       # the rating of a rewrite that is not in the request, and the comments: never after the reference entries
    if reference_text.strip() or answer.strip() or fixed or ahead:
        user = "PROMPT TO REWRITE:\n" + user           # with a dictionary after it or comments before it, a model must still know which part is the request
        system += "\n\n" + pick(prompts, "request_prompt")
    user = "\n\n".join([*ahead, user])
    summary, rounds = "", ()
    if convo and (history or convo.get("summary")) and sampling.get("image") is None:
        # real turns: the model's own earlier answers (with their ratings) go in as turns of their own, the person's part being only their comments; the summary into the system turn
        rounds = tuple(shown_turns(convo.get("turns"), convo.get("pending_rating"), convo.get("pending_scene")))
        system += "\n\n" + pick(prompts, "turns_prompt")
        user = "NEW REQUEST:\n" + user                                      # the label marks the last turn as the one to answer, whatever the earlier turns asked
        if str(convo.get("summary") or "").strip():
            summary = "\n\nSUMMARY OF THE CONVERSATION SO FAR:\n" + str(convo["summary"]).strip()
    elif history:
        system += "\n\n" + pick(prompts, "conversation_prompt")
        user = str(history) + user
    system = expand_macros(system, macros) + summary
    earlier = "".join(f"EARLIER TURN {i}\n" + (f"USER: {q}\n" if q else "") + f"MODEL: {a}\n\n" for i, (q, a) in enumerate(rounds, 1))
    info["sent"] = f"SYSTEM:\n{system}\n\n{earlier}USER:\n{user}"          # exactly what the model is given, whatever switches are on
    raw, status = generate(clip, system, user, rounds=rounds, **sampling)
    info["thinking"] = extract_thinking(raw)
    cleaned = clean(raw)
    if history or rounds:
        cleaned = cut_chat_echo(cleaned)
    out, overran = trim_runaway(cleaned, max_length=sampling.get("max_length"))
    if overran == "repeat":
        status += ("; the model repeated itself instead of stopping and was cut at a sentence "
                   "(a model with a trained chat head does not do this)")
    elif overran:
        status += "; the answer reached the Max length setting and was cut there"
    if not out:
        return original, (status if "failed" in status or "unavailable" in status
                          else "the model returned nothing; prompt unchanged"), info
    visible = "".join(out.split())
    if not re.search(r"[^\W\d_]{2,}", out) or sum(c.isalpha() for c in visible) < len(visible) // 4:
        # Seen on a real GPU: an encoder that is not a chat model answered with 400 commas, and that WAS sent
        # on to the video model, which then made something unrelated to the prompt.
        return original, ("the model wrote no usable words (" + out[:20].replace("\n", " ")
                          + "...); prompt unchanged. This text encoder may not be a chat model"), info
    passes = 0
    for _ in range(max(0, min(int(refine or 0), 3))):                       # the model checks its own rewrite against the rules and improves it
        better = refine_once(clip, system, user, out, prompts, macros, **sampling)
        if not better:
            break
        out, passes = better, passes + 1
    info.update(after=out, ok=True)
    return out, f"{status}{f'; refined {passes}x' if passes else ''}; prompt {len(original)} -> {len(out)} chars", info


def refine_once(clip, system, user, draft, prompts=None, macros=None, **sampling):
    """-> the improved rewrite after one self-check, or "" when the model gave nothing usable (the draft then stands)."""
    ask = f"RULES YOU WROTE UNDER:\n{system}\n\nWHAT YOU WERE GIVEN:\n{user}\n\nYOUR REWRITE:\n{draft}"
    rule = pick(prompts, "refine_prompt")
    raw, status = generate(clip, expand_macros(rule, macros), ask, **sampling)               # the picture goes with it: the check must see what the rewrite was written from
    text = clean(raw)
    parts = re.split(r"(?im)\**\bFINAL\b(?:\s+(?:PROMPT|REWRITE|VERSION))?\**\s*:\**", text)
    if len(parts) > 1:
        text = parts[-1]
    elif "FINAL:" in rule:                       # what it was told to write was not reached: these words are about the rewrite, not the rewrite
        return ""
    text, _ = trim_runaway(cut_chat_echo(text.strip()), max_length=sampling.get("max_length"))
    visible = "".join(text.split())
    if not text or not re.search(r"[^\W\d_]{2,}", text) or sum(c.isalpha() for c in visible) < len(visible) // 4 or "failed" in status:
        return ""
    return text.strip()


def converse(clip, message, *, convo=None, notes="", prompts=None, macros=None, system_extra="", helper_text="", **sampling):
    """-> (reply, status, notes to add, notes to drop, the model's thinking): one live chat answer inside the conversation, under its own system prompt (not the rewrite's).
    `convo`: {"summary", "turns"} as in enhance(). `helper_text`: the Helper's own instructions, which stand in for the Chat tab's.
    Macros are filled in the prompts, never in what is told as it is (`helper_text`, the summary)."""
    message = str(message or "").strip()
    if not message:
        return "", "the message is empty", [], [], ""
    system = ("" if helper_text else pick(prompts, "chat_prompt") + "\n") + pick(prompts, "notes_prompt") + notes_system(notes, numbered=True) + (("\n\n" + system_extra) if system_extra else "")
    system, rounds, user = ((helper_text + "\n\n") if helper_text else "") + expand_macros(system, macros), (), message
    convo = convo or {}
    if convo.get("turns") or convo.get("summary"):
        rounds = tuple(shown_turns(convo.get("turns")))
        if str(convo.get("summary") or "").strip():
            system += "\n\nSUMMARY OF THE CONVERSATION SO FAR:\n" + str(convo["summary"]).strip()
    raw, status = generate(clip, system, user, rounds=rounds, **{**sampling, "image": None})
    body, add, drop = parse_notes(without_thinking(raw))            # what it only thought of is no wish
    text, _ = trim_runaway(cut_chat_echo(clean(body, notes=False)), max_length=sampling.get("max_length")) if sampling.get("max_length") else (cut_chat_echo(clean(body, notes=False)), "")      # unlimited: only the engine's own loop guard may stop it
    if not text:
        return "", (status if "failed" in status or "unavailable" in status else "the model returned nothing"), [], [], extract_thinking(raw)
    return text, status, add, drop, extract_thinking(raw)


def notes_lines(notes) -> list:
    """The standing notes as a list of lines (blank lines dropped)."""
    return [line.strip() for line in str(notes or "").splitlines() if line.strip()]


MACROS = {
    "PREVIOUS_MODEL_OUTPUT": "The last rewrite the model wrote.",
    "MODEL_OUTPUTS_HISTORY": "Every earlier rewrite except the last one.",
    "CURRENT_PROMPT": "The prompt being rewritten now.",
    "RULES_SHEET": "Your system prompts, each with its purpose (used by the rule that lets the model edit them).",
    "PROMPT_PREFIX": "The fixed text before it (the global prefix, in Only my own text mode).",
    "PROMPT_POSTFIX": "The fixed text after it (the global postfix, in Only my own text mode).",
    "PREVIOUS_PROMPT": "The prompt of the last rewrite.",
    "PROMPTS_HISTORY": "The prompts of every earlier rewrite except the last one.",
    "LAST_USER_COMMENT": "Your last comment.",
    "COMMENTS_HISTORY": "Every earlier comment except the last one.",
    "LAST_CHAT_MESSAGE": "Your last message in the Chat tab (in a chat answer: the one being answered).",
    "CHAT_MESSAGE_HISTORY": "Every earlier message of yours in the Chat tab except the last one.",
    "LAST_CHAT_REPLY": "The model's last answer in the Chat tab.",
    "CHAT_REPLY_HISTORY": "Every earlier chat answer of the model except the last one.",
    "ASPECT_RATIO": "The target aspect ratio of the clip (from the scene's aspect ratio source picture, else the project size), such as 16:9 landscape (empty when the app did not say).",
    "VIDEO_LENGTH": "The estimated length of the clip being made, with its frames and rate (empty when the app did not say).",
    "RATING": "The rating line passed with this request (empty unless Pass the rating is on).",
    "LAST_RATING": "The rating line of the last earlier request that had one.",
    "RATINGS_HISTORY": "Every earlier rating line except the last one.",
    "NOTES": "Your standing Notes, one per line.",
    "CONVERSATION_SUMMARY": "The notes that replaced the turns that were shortened.",
    "CONVERSATION": "The turns still kept, oldest first: requests, comments, ratings, answers and chat messages.",
}      # what a [[NAME]] may be written for in any system prompt, and means


def macro_values(turns=(), summary="", comments=(), notes="", prompt="", rating="", chat_message="", prefix="", postfix="", rules="", length="", aspect="") -> dict:
    """-> {macro name: its text} from what the conversation holds (`turns` before this request; `chat_message`: the message being answered, if any)."""
    cut = lambda x: str(x).strip()      # noqa: E731
    turns = [t for t in turns if isinstance(t, dict)]
    rewrites = [t for t in turns if t.get("kind") != "chat"]
    chats = [t for t in turns if t.get("kind") == "chat"]
    said = [cut(t["request"]) for t in chats] + ([cut(chat_message)] if str(chat_message).strip() else [])
    remarks = [cut(c) for c in comments if str(c).strip()]
    prompts = [cut(t.get("prompt") if t.get("prompt") is not None else t.get("request", "")) for t in rewrites]
    outputs = [cut(t.get("reply", "")) for t in rewrites]
    replies = [cut(t.get("reply", "")) for t in chats]
    rated = [cut(t["rating"]) for t in rewrites if str(t.get("rating") or "").strip()]
    none = "(nothing yet: none was given so far)"
    last = lambda xs: xs[-1] if xs else none                                               # noqa: E731
    older = lambda xs: "\n".join(f"- {x}" for x in xs[:-1]) if len(xs) > 1 else none      # noqa: E731
    lines = [x for x in notes_lines(notes)]
    return {"PREVIOUS_MODEL_OUTPUT": last(outputs), "MODEL_OUTPUTS_HISTORY": older(outputs), "CURRENT_PROMPT": cut(prompt) or none,
            "RULES_SHEET": str(rules or "").strip() or none, "VIDEO_LENGTH": str(length or "").strip() or "(not known)", "ASPECT_RATIO": str(aspect or "").strip() or "(not known)", "PROMPT_PREFIX": str(prefix or "").strip() or "(none)", "PROMPT_POSTFIX": str(postfix or "").strip() or "(none)", "PREVIOUS_PROMPT": last(prompts), "PROMPTS_HISTORY": older(prompts), "LAST_USER_COMMENT": last(remarks), "COMMENTS_HISTORY": older(remarks),
            "LAST_CHAT_MESSAGE": last(said), "CHAT_MESSAGE_HISTORY": older(said), "LAST_CHAT_REPLY": last(replies), "CHAT_REPLY_HISTORY": older(replies),
            "RATING": str(rating or "").strip() or none, "LAST_RATING": last(rated), "RATINGS_HISTORY": older(rated), "NOTES": "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1)) or none,
            "CONVERSATION_SUMMARY": str(summary or "").strip() or none,
            "CONVERSATION": transcript(turns) or none}


def expand_macros(text, values) -> str:
    """[[NAME]] -> its text. A name that is not a macro stays as written."""
    return re.sub(r"\[\[([A-Z_]+)\]\]", lambda m: str((values or {}).get(m.group(1), m.group(0))), str(text or ""))


def notes_system(notes, numbered=False) -> str:
    """The notes as the part of the instructions that always applies ("" without any)."""
    lines = notes_lines(notes)
    if not lines:
        return ""
    body = "\n".join(f"{i}. {x}" if numbered else f"- {x}" for i, x in enumerate(lines, 1))
    return "\n\nSTANDING NOTES from the user (they always apply):\n" + body


# A small model dresses the line up: "**REMEMBER:** x", "- Remember: x", "> REMEMBER : x", "(REMEMBER: x)".
_DRESS = r"[ \t>\-*•_`\"'(\[]*"
_NOTE_OP = re.compile(r"(?im)(?:^|(?<=[.!?])[ \t]+)" + _DRESS + r"(REMEMBER|FORGET)" + r"[*_`\"']*[ \t]*[:：][*_`\"']*[ \t]*(.+?)[ \t]*$")


def parse_notes(text):
    """-> (the answer without its REMEMBER/FORGET lines, [notes to add], [numbers or texts to drop])."""
    add, drop = [], []
    for kind, value in _NOTE_OP.findall(str(text or "")):
        (add if kind.upper() == "REMEMBER" else drop).append(value.strip().strip('"*_`)]\' '))
    return _NOTE_OP.sub("", str(text or "")).strip(), add, drop
