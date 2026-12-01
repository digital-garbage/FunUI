"""The prompt enhancer's logic: what the model is asked, and how its answer is
cleaned. Pure text in, text out -- the node (nodes.py) only wires a CLIP to it.

Every failure path returns the ORIGINAL prompt. An enhancer that empties the
prompt would render a blank video and blame the model.
"""

from __future__ import annotations

import inspect
import json
import random
import re
import time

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

#: what the Style choice selects; "default" must stay SYSTEM_PROMPT so an old workflow rewrites as before
STYLES = {"default": SYSTEM_PROMPT, "dynamic": DYNAMIC_PROMPT}
REQUEST_RULE = "The text under PROMPT TO REWRITE is the request: rewrite it. Whatever comes after it (a dictionary of entries, notes, a rating) is reference for you, not part of the prompt."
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

CHAT_SYSTEM = """REVISION: this time the user is giving feedback on your earlier rewrite.
The message has labelled parts: ORIGINAL PROMPT (what the user wrote), YOUR LATEST REWRITE (your last answer, if shown) and USER FEEDBACK (their comments, oldest first).
- Start from YOUR LATEST REWRITE (or the ORIGINAL PROMPT if none is shown) and change it as the feedback asks. Apply every comment; when two disagree, the later one wins.
- Keep everything the feedback does not ask to change.
- The feedback is instructions to you, not prompt text: never quote it, mention it or append it.
Output only the revised prompt, nothing else."""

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
COMPACT_HELPER_SYSTEM = """You are writing a summary of a conversation between a user and an assistant that controls a video project for them: it changes project settings, scenes, prompts and presets with tools, and each change needs the user's approval.

Your summary must include:

* What the user asked for, their preferences and corrections, and any rules they gave; compact and concise while preserving the full meaning;
* What the assistant did or proposed (changes made, changes refused, tools used, results) and what is still open or unfinished; compact and concise while preserving the full meaning.


Do not continue the conversation and do not carry out any request in it. Do not output anything non-essential for the summary (e.g. the assistant's own thoughts).

Your final answer is only a summary for the assistant to read."""
COMPACT_ASK = "Write the summary of the conversation above."
COMPACT_THINK_TOKENS = 3000  # the same with a thinking model: its reasoning comes out of this budget first
COMPACT_TOKENS = 600         # longest summary the model may write
COMPACT_AT = 0.8             # compact once a request would fill this share of the context window
DEFAULT_WINDOW = 32768       # the working window when the model does not say or reports more, and nothing is set
CONVO_KEEP = 200             # turns a compacting conversation holds in memory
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
PROMPT_FIELDS = {"chat_prompt": "CHAT_REPLY_SYSTEM", "notes_prompt": "NOTES_RULE", "compact_prompt": "COMPACT_SYSTEM", "revision_prompt": "CHAT_SYSTEM",
                 "conversation_prompt": "CONVO_SYSTEM", "turns_prompt": "CONVO_NATIVE_SYSTEM", "marks_prompt": "MARKS_RULE", "fixed_prompt": "FIXED_RULE", "edit_prompt": "SELF_EDIT_RULE", "refine_prompt": "REFINE_RULE"}      # node input -> the built-in text an empty one means


def defaults() -> dict:
    """What each empty system prompt field means, by the node input's name."""
    return {k: globals()[v] for k, v in PROMPT_FIELDS.items()}


def pick(prompts, field) -> str:
    """The person's own text for a system prompt field, or the built-in one while it is empty."""
    return str((prompts or {}).get(field) or "").strip() or defaults()[field]


NOTES_CHARS = 2000           # longest notes text sent
CONVO_TURNS = 8              # how many earlier turns a conversation sends
CONVO_CHARS = 1500           # longest earlier request or answer sent, in characters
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
    {block, words|keys, vocab, whole, constant}. A missing shortcut or an unreadable
    file is skipped and said so -- through `say` when given. `library` (shortcut dicts) and `loaded` ({path: parsed file}) are what
    the person's own computer sent with the run: a backend elsewhere has neither their shortcuts nor their files."""
    say = say or (lambda m: log.warning("FunUI Prompt enhancer", m))

    def sc_entry(sc):
        reps = [r for r in sc.replacements if r.strip()]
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
            picked.append(sc_entry(library[name.lower()]))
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
    """Appended after the prompt the model rewrites. Per group: the entries the prompt
    mentions, or the whole group when it mentions none (the model may need what the
    prompt does not name). Shortcuts are mentioned by name, trigger, content or any
    meaningful word of those; lore by its keywords, a constant entry joining any match."""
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
        hit = [e for e in group if mentioned(e)]
        if hit:
            hit = [e for e in group if e.get("constant") or e in hit]
        blocks += [e["block"] if names else e.get("bare", e["block"]) for e in (hit or group)]
    if not blocks:
        return ""
    return "\n\n" + (str(intro or "").strip() or (REFERENCE_INTRO if names else BARE_INTRO)) + "\n\n" + "\n\n".join(blocks)


# --- chat --------------------------------------------------------------------

def chat_block(chat, scene=None) -> str:
    """The user's comments on earlier rewrites as the labelled part of the message:
    the LATEST rewrite of this prompt and every comment since Reset, oldest first.
    `chat` is a list of rounds {"rewrites": {"whole"|"<scene index>": text}, "comment"}.
    Only the latest rewrite is shown (a model shown several picks one to repeat);
    every comment stays, because the user expects all of them to still hold."""
    rounds = [r for r in (chat or []) if isinstance(r, dict) and str(r.get("comment") or "").strip()]
    if not rounds:
        return ""
    key = "whole" if scene is None else str(scene)
    latest = ""
    for r in rounds:
        rewrites = r.get("rewrites") if isinstance(r.get("rewrites"), dict) else {}
        prev = rewrites.get(key)
        if prev is None and len(rewrites) == 1:
            prev = next(iter(rewrites.values()))
        if str(prev or "").strip():
            latest = str(prev).strip()
    parts = []
    if latest:
        parts.append("YOUR LATEST REWRITE:\n" + latest)
    parts.append("USER FEEDBACK (oldest first):\n" + "\n".join("- " + str(r["comment"]).strip() for r in rounds))
    return "\n\n" + "\n\n".join(parts)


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
        out.append((f"User commented: {said}" if said else "", (answer[:CONVO_CHARS].rstrip() + " [...]" if len(answer) > CONVO_CHARS else answer) + (f"\n{line}" if line else "")))
    return out


def convo_block(turns, summary="", keep=CONVO_TURNS, pending="", pending_scene="") -> str:
    """The earlier turns of a conversation as the first part of the message (oldest first, newest `keep` only), after the
    summary of the turns that were compacted."""
    rows = shown_turns(turns, pending, pending_scene)[-keep:]
    summary = str(summary or "").strip()
    if not rows and not summary:
        return ""
    cut = lambda x: str(x).strip()[:CONVO_CHARS + 200]      # noqa: E731   (the answer was cut before its rating was added)
    head = f"SUMMARY OF THE CONVERSATION SO FAR:\n{summary}\n\n" if summary else ""
    body = ("EARLIER IN THIS CONVERSATION (oldest first):\n" + "\n".join((f"{cut(a)}\n" if a else "") + f"You: {cut(r)}" for a, r in rows) + "\n\n") if rows else ""
    return head + body + "NEW REQUEST:\n"


def context_window(clip) -> int:
    """What the loaded text model says its context size is (tokens), or 0 when it does not say."""
    if getattr(clip, "max_context", 0):
        return int(clip.max_context)
    seen, stack = set(), [getattr(clip, "cond_stage_model", None)]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        n = getattr(getattr(node, "config", None), "max_position_embeddings", None)
        if isinstance(n, int) and n > 0:
            return n
        for name in ("transformer", "model", "clip", "llama_model", "gemma3_12b", "qwen3_8b"):
            stack.append(getattr(node, name, None))
        stack.extend(v for v in getattr(node, "__dict__", {}).values() if hasattr(v, "config") or hasattr(v, "transformer"))
    return 0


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


def compact_turn(t, cut, aside=(), helper=False) -> str:
    """One turn of the transcript for the note-taker, each part labelled. The person's prompts are never in it: only the writer's answers
    and what the person said about them (chat messages, comments, ratings). `aside`: ratings of this answer that came with later requests."""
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


def transcript(turns, cut, helper=False) -> str:
    """The turns for the note-taker. A rating goes beside the answer it is about: right before the next answer when that is the answer
    it rates, otherwise after the answer it names."""
    turns = [t for t in turns if isinstance(t, dict)]
    targets = rating_targets(turns)
    prior = {i: max((j for j in range(i) if turns[j].get("kind") != "chat"), default=None) for i in targets}
    away = {i for i, j in targets.items() if j != prior[i]}
    aside = {}
    for i in away:
        aside.setdefault(targets[i], []).append(turns[i]["rating"])
    return "\n\n".join(compact_turn({**t, "rating_here": (i in targets and i not in away) or not any(u.get("kind") != "chat" for u in turns[:i])}, cut, aside.get(i, ()), helper) for i, t in enumerate(turns))


def compact(clip, summary, turns, prompts=None, macros=None, helper=False, **sampling):
    """-> new notes text of the old notes plus these turns, or "" when the model could not write them."""
    cut = lambda x: str(x).strip()[:CONVO_CHARS]      # noqa: E731
    text = (f"EARLIER SUMMARY:\n{summary}\n\n" if summary else "") + "CONVERSATION:\n" + transcript(turns, cut, helper) + "\n\n" + COMPACT_ASK
    # A repetition penalty would punish the notes for using the words they are about. Gemma 4 thinks first, with Google's own sampling.
    plain = {"max_length": COMPACT_TOKENS, "do_sample": False, "thinking": False, "repetition_penalty": 1.0}
    gemma = {"max_length": COMPACT_THINK_TOKENS, "do_sample": True, "thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.05,
             "repetition_penalty": 1.0, "presence_penalty": 0.0, "seed": 0}
    raw, _ = generate(clip, expand_macros(COMPACT_HELPER_SYSTEM if helper and not str((prompts or {}).get("compact_prompt") or "").strip() else pick(prompts, "compact_prompt"), macros), text, **{**sampling, **(gemma if turn_style(clip) in ("gemma4", "engine") else plain), "image": None})
    return clean(raw)


def briefing_question(clip, text, *, system="", reference_text="", notes="", earlier=(), **sampling) -> str:
    """The one question the model would like answered before it rewrites `text` ("" when it needs none or could not say)."""
    from . import briefing
    body = "\n\n".join(x for x in (f"INSTRUCTIONS:\n{system}" if system else "", f"REFERENCE:\n{reference_text}" if reference_text else "",
                                    f"NOTES:\n{notes}" if str(notes or "").strip() else "",
                                    ("ALREADY ASKED IN THIS RUN (do not ask these again):\n" + "\n".join(f"- {q} -> {a or '(no answer)'}" for q, a in earlier)) if earlier else "", f"PROMPT TO REWRITE:\n{text}") if x)
    plain = {"max_length": 160, "do_sample": False, "thinking": False, "repetition_penalty": 1.0}
    raw, _ = generate(clip, briefing.QUESTION_SYSTEM, body, **{**sampling, **plain})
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


def clean(raw, notes=True) -> str:
    """Strip what a chat model wraps around a prompt it was asked to output bare:
    thinking traces, code fences, "Here is..." preambles, whole-answer quotes.
    Quotes INSIDE the prompt survive -- speech is quoted on purpose."""
    text = str(raw or "")
    text = re.sub(r"(?is).*?</think>", "", text)
    text = re.sub(r"(?is)<think>.*", "", text)
    text = re.sub(r"```[a-zA-Z]*\n?", "", text).replace("```", "")
    text = re.sub(r"(?i)^[\s*_#]*(here(?:'s| is)[^:\n]*:|(?:final |rewritten |new |revised )?(?:output|prompt|rewrite|result)\s*:)[\s*_]*", "", text.strip())
    if notes:
        text = re.sub(r"(?is)\n\s*\n[\s*_(\[-]*(?:notes?|explanation|changes made|what i changed|reasoning)\s*[:)\]*].*$", "", text)         # a closing note about what was done is not part of the prompt
    text = text.strip().strip("`").strip()
    if len(text) > 1 and text[0] in "\"'“" and text[-1] in "\"'”":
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

def generation_device(clip) -> str:
    """Where the text generation actually ran -- reported, not assumed. A 32B encoder
    sharing a card with the DiT can end up on the CPU: minutes per call, invisible
    from the text alone."""
    for path in (("patcher", "load_device"), ("_device",), ("device",)):
        probe = clip
        for name in path:
            probe = getattr(probe, name, None)
            if probe is None:
                break
        if probe is not None:
            return str(probe)
    return "an unreported device"


def _accepted(fn, swallows=False):
    """Names `fn` takes, or None when it cannot be read or takes anything. A **kwargs
    catch-all counts as taking anything, unless `swallows`: a tokenizer's **kwargs ignores
    what it is given -- except the names its body reads back out of it (Qwen3-VL reads
    `kwargs.get("image")`), which count."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    names = set(params)
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        if not swallows:
            return None
        try:
            names |= set(re.findall(r"""\bkwargs\.get\(\s*["'](\w+)["']""", inspect.getsource(fn)))
            names |= set(re.findall(r"""\bkwargs\[\s*["'](\w+)["']\s*\]""", inspect.getsource(fn)))
        except (OSError, TypeError):
            pass
    return names


def _is_gemma4(tokenizer) -> bool:
    return any(c.__name__ == "Gemma4_Tokenizer" for c in type(tokenizer).__mro__)


def turn_style(clip) -> str:
    """How this encoder takes real role-tagged turns: "engine" (our own), "gemma4", "gemma3" or "chatml" (the Qwen family): a text that opens
    with the format's own turn marker is used as written. "" when it has no such format we can trust."""
    if getattr(clip, "is_engine", False):
        return "engine"
    outer = getattr(clip, "tokenizer", None)
    stock = getattr(getattr(outer, "tokenize_with_weights", None), "__qualname__", "").startswith("SD1Tokenizer.")
    inner = (getattr(outer, getattr(outer, "clip", None) or "", None) if stock else None) or outer
    if inner is None:
        return ""
    names = {c.__name__ for c in type(inner).__mro__}
    if "Gemma4_Tokenizer" in names:
        return "gemma4"
    if "Gemma3_Tokenizer" in names:
        return "gemma3"
    if any(n.startswith("Qwen") for n in names):
        return "chatml"
    return ""


def native_turns(clip) -> bool:
    """True when this encoder takes a conversation as real role-tagged turns."""
    return bool(turn_style(clip))


def role_text(style, system, rounds, user) -> str:
    """The Gemma 3 or ChatML (Qwen) conversation as written: a system turn, each earlier request and answer, then the new request, the model's turn open."""
    if style == "gemma3":
        turn = lambda role, body: f"<start_of_turn>{role}\n{body}<end_of_turn>\n"      # noqa: E731
        sys_turn = turn("system", system) if str(system).strip() else ""
        return sys_turn + "".join((turn("user", q) if q else "") + turn("model", a) for q, a in rounds) + turn("user", user) + "<start_of_turn>model\n"
    turn = lambda role, body: f"<|im_start|>{role}\n{body}<|im_end|>\n"                # noqa: E731
    sys_turn = turn("system", system) if str(system).strip() else ""
    return sys_turn + "".join((turn("user", q) if q else "") + turn("assistant", a) for q, a in rounds) + turn("user", user) + "<|im_start|>assistant\n"


def gemma4_text(system, rounds, user, *, thinking=False, picture=False, primed=False) -> str:
    """Gemma 4's own conversation format: a system turn, every earlier request and answer as user and model turns, then the new request."""
    think = "<|think|>\n" if thinking else ""
    sys_turn = f"<|turn>system\n{think}{system}<turn|>\n" if (thinking or str(system).strip()) else ""
    past = "".join((f"<|turn>user\n{q}<turn|>\n" if q else "") + f"<|turn>model\n{a}<turn|>\n" for q, a in rounds)
    media = "\n\n<|image><|image|><image|>\n\n" if picture else ""
    opened = "<|channel>thought\n<channel|>" if primed and not thinking else ""
    return f"{sys_turn}{past}<|turn>user\n{user}{media}<turn|>\n<|turn>model\n{opened}"


def generate(clip, system, user, *, seed=None, rounds=(), image=None, thinking=False, max_length=400,
             temperature=0.7, top_p=0.92, top_k=50, min_p=0.05, repetition_penalty=1.3,
             presence_penalty=0.0, do_sample=True):
    """(raw text, status). Through a CLIP that exposes ComfyUI's generate/decode pair.
    No ComfyUI tokenizer takes a system prompt (they swallow unknown kwargs), so the
    instructions go first in the user turn, inside the model's own chat template --
    which is also what places an image marker."""
    if getattr(clip, "is_engine", False):         # our own transformers engine, not ComfyUI's text generation
        return clip.run(system, user, rounds=rounds, image=image, thinking=thinking, max_length=max(32, int(max_length)) if max_length else 0, temperature=temperature,
                        top_p=top_p, top_k=top_k, min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, do_sample=do_sample, seed=seed)
    if isinstance(image, (list, tuple)):          # ComfyUI's own text encoders take one picture
        image = image[0] if image else None
    if clip is None or not hasattr(clip, "generate") or not hasattr(clip, "decode"):
        return "", ("unavailable: the connected CLIP does not expose text generation; wire a "
                    "generation-capable text encoder")
    max_length = max(32, int(max_length)) if max_length else 4096          # ComfyUI's generation needs a number
    started = time.time()
    notes = []
    try:
        outer = getattr(clip, "tokenizer", None)
        # The stock SD1Tokenizer forwards its kwargs to the per-encoder tokenizer, which then
        # decides; a model that overrides it (MiniMax H3) is the one that decides.
        stock = getattr(getattr(outer, "tokenize_with_weights", None), "__qualname__", "").startswith("SD1Tokenizer.")
        inner = (getattr(outer, getattr(outer, "clip", None) or "", None) if stock else None) or outer
        takes = _accepted(getattr(inner, "tokenize_with_weights", None), swallows=True)
        merged = f"{system}\n\n{user}" if str(system).strip() else str(user)
        style = turn_style(clip)
        real = bool(style) and (bool(rounds) or bool(str(system).strip())) and (takes is None or "skip_template" in takes) and (style == "gemma4" or image is None)      # Qwen and Gemma 3 place a picture themselves: with one, the template is theirs
        if real and style in ("gemma3", "chatml"):
            merged = role_text(style, system, rounds, user)
            notes.append("the conversation went in as real turns")
        elif real:
            merged = gemma4_text(system, rounds, user, thinking=thinking, picture=image is not None and (takes is None or "image" in takes),
                                 primed=bool(getattr(inner, "prime_empty_thought", False)))
            notes.append("the conversation went in as real turns")
        # Only what this encoder's tokenizer really takes: the others swallow unknown kwargs
        # silently, so a picture or chat template would be dropped while the status said "generated".
        tk = {"min_length": 1}                       # Gemma pads to 1024 otherwise
        for name, value in (("skip_template", real), ("thinking", bool(thinking))):
            if takes is None or name in takes:
                tk[name] = value
        if image is not None:
            if takes is None or "image" in takes:
                tk["image"] = image
            else:
                notes.append("this text encoder takes no picture, so only the text was sent")
        if takes is not None and "skip_template" not in takes:
            notes.append("this text encoder has no chat template, so the instructions went in as raw text")
        try:
            tokens = clip.tokenize(merged, **tk)
        except TypeError:                            # a CLIP wrapper with a fixed signature
            tokens = clip.tokenize(merged, **({"image": image} if image is not None else {}))
        sampling = bool(do_sample) and float(temperature) > 0     # temperature 0 would divide by zero
        kwargs = dict(do_sample=sampling, max_length=max_length, temperature=max(float(temperature), 0.01),
                      top_k=int(top_k), top_p=float(top_p), min_p=float(min_p),
                      repetition_penalty=float(repetition_penalty), no_repeat_ngram_size=5,
                      presence_penalty=float(presence_penalty),
                      # ComfyUI seeds a torch Generator with this when sampling: None raises
                      seed=int(seed) if seed else random.randrange(1, 2 ** 31))
        accepted = _accepted(getattr(clip, "generate", None))
        if accepted is not None:
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        ids = clip.generate(tokens, **kwargs)
        text = str(clip.decode(ids, skip_special_tokens=True) or "").strip()
        return text, (f"generated {len(text)} chars in {time.time() - started:.1f}s on "
                      f"{generation_device(clip)} (cap {max_length} tokens)"
                      + "".join(f"; {n}" for n in notes))
    except Exception as exc:                                    # noqa: BLE001
        return "", f"generation failed: {exc}"


def enhance(clip, text, *, system="", reference_text="", chat="", style="default", note="", history="", convo=None, notes="", prompts=None, macros=None, refine=0, **sampling):
    """-> (text, status, info). On any failure the ORIGINAL text comes back."""
    original = str(text or "").strip()
    info = {"before": original, "after": original, "thinking": "", "sent": "", "ok": False}
    if not original:
        return text, "skipped: the prompt is empty", info
    system = str(system or "").strip() or STYLES.get(style, SYSTEM_PROMPT)       # typed instructions win over the style
    system += notes_system(notes)
    user = original + str(reference_text or "")
    if chat:
        # Labelled parts plus a revision rule in the SYSTEM turn: with the conversation merely
        # appended, a model rewrote it as more prompt text and echoed it back.
        system += "\n\n" + pick(prompts, "revision_prompt")
        user = "ORIGINAL PROMPT:\n" + user + str(chat)
    note = str(note or "").strip()
    if note:                                            # one closing line, after everything else in the request
        user += "\n\n" + note
    fixed = any(str((macros or {}).get(k) or "").strip() not in ("", "(none)") for k in ("PROMPT_PREFIX", "PROMPT_POSTFIX"))       # a prefix or postfix is told in the system turn
    if not chat and (str(reference_text or "").strip() or note or fixed):
        user = "PROMPT TO REWRITE:\n" + user           # with a dictionary or notes after it, a model must still know which part is the request
        system += "\n\n" + REQUEST_RULE
    rounds = ()
    if convo and (history or convo.get("summary")) and native_turns(clip) and (sampling.get("image") is None or turn_style(clip) == "gemma4"):
        # real turns: the model's own earlier answers (with their ratings) go in as turns of their own, the person's part being only their comments; the summary into the system turn
        rounds = tuple((a[:CONVO_CHARS], r[:CONVO_CHARS + 200]) for a, r in shown_turns(convo.get("turns"), convo.get("pending_rating"), convo.get("pending_scene"))[-int(convo.get("keep") or CONVO_TURNS):])
        system += "\n\n" + pick(prompts, "turns_prompt")
        if not rounds and str(convo.get("pending_rating") or "").strip():
            user = str(convo["pending_rating"]).strip() + "\n\n" + user          # its answer was just folded into the summary: the rating still reaches the model
        user = "NEW REQUEST:\n" + user                                      # the label marks the last turn as the one to answer, whatever the earlier turns asked
        if str(convo.get("summary") or "").strip():
            system += "\n\nSUMMARY OF THE CONVERSATION SO FAR:\n" + str(convo["summary"]).strip()
    elif history:
        system += "\n\n" + pick(prompts, "conversation_prompt")
        user = str(history) + user
    system = expand_macros(system, macros)
    earlier = "".join(f"EARLIER TURN {i}\n" + (f"USER: {q}\n" if q else "") + f"MODEL: {a}\n\n" for i, (q, a) in enumerate(rounds, 1))
    info["sent"] = f"SYSTEM:\n{system}\n\n{earlier}USER:\n{user}"          # exactly what the model is given, whatever switches are on
    raw, status = generate(clip, system, user, rounds=rounds, **sampling)
    info["thinking"] = extract_thinking(raw)
    cleaned = clean(raw)
    if chat or history or rounds:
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
    raw, status = generate(clip, expand_macros(pick(prompts, "refine_prompt"), macros), ask, **sampling)               # the picture goes with it: the check must see what the rewrite was written from
    text = clean(raw)
    if "FINAL:" in text:
        text = text.rsplit("FINAL:", 1)[1]
    text, _ = trim_runaway(cut_chat_echo(text.strip()), max_length=sampling.get("max_length"))
    visible = "".join(text.split())
    if not text or not re.search(r"[^\W\d_]{2,}", text) or sum(c.isalpha() for c in visible) < len(visible) // 4 or "failed" in status:
        return ""
    return text.strip()


def converse(clip, message, *, convo=None, notes="", prompts=None, macros=None, system_extra="", **sampling):
    """-> (reply, status, notes to add, notes to drop, the model's thinking): one live chat answer inside the conversation, under its own system prompt (not the rewrite's).
    `convo`: {"summary", "turns", "keep"} as in enhance()."""
    message = str(message or "").strip()
    if not message:
        return "", "the message is empty", [], [], ""
    system, rounds, user = pick(prompts, "chat_prompt") + "\n" + pick(prompts, "notes_prompt") + notes_system(notes, numbered=True) + (("\n\n" + system_extra) if system_extra else ""), (), message
    convo = convo or {}
    if native_turns(clip) and (convo.get("turns") or convo.get("summary")):
        rounds = tuple((a[:CONVO_CHARS], r[:CONVO_CHARS + 200]) for a, r in shown_turns(convo.get("turns"))[-int(convo.get("keep") or CONVO_TURNS):])
        if str(convo.get("summary") or "").strip():
            system += "\n\nSUMMARY OF THE CONVERSATION SO FAR:\n" + str(convo["summary"]).strip()
    else:
        user = convo_block(convo.get("turns"), convo.get("summary"), int(convo.get("keep") or CONVO_TURNS)) + message
    raw, status = generate(clip, expand_macros(system, macros), user, rounds=rounds, **{**sampling, "image": None})
    body, add, drop = parse_notes(raw)
    text, _ = trim_runaway(cut_chat_echo(clean(body, notes=False)), max_length=sampling.get("max_length")) if sampling.get("max_length") else (cut_chat_echo(clean(body, notes=False)), "")      # unlimited: only the engine's own loop guard may stop it
    if not text:
        return "", (status if "failed" in status or "unavailable" in status else "the model returned nothing"), [], [], extract_thinking(raw)
    return text, status, add, drop, extract_thinking(raw)


def notes_lines(notes) -> list:
    """The standing notes as a list of lines (blank lines dropped, the whole kept under NOTES_CHARS)."""
    out, used = [], 0
    for line in str(notes or "").splitlines():
        line = line.strip()
        if line and used + len(line) <= NOTES_CHARS:
            out.append(line)
            used += len(line)
    return out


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
    cut = lambda x: str(x).strip()[:CONVO_CHARS]      # noqa: E731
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
            "CONVERSATION": transcript(turns, cut) or none}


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
