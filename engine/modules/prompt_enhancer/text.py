"""What the model is asked and how its answer is cleaned. Pure text in, text out (ported from v5's enhancer)."""

import re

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

STYLES = {"default": SYSTEM_PROMPT, "dynamic": DYNAMIC_PROMPT}
CHARS_PER_TOKEN = 4
REPEAT_LIMIT = 3

_MARKUP = re.compile(r"\([^()]*:\s*[\d.]+\)|\[[^\]]*\|[^\]]*\]|⟦[^⟧]*⟧")
_MASK = re.compile(r"\{M(\d+)\}")
MARKS_RULE = ("The text has marks like {M1}, {M2}. Keep every mark exactly as written, once each, "
              "in a place where it still makes sense. Never explain or change a mark.")


def mask_markup(text):
    """-> (text, marks): each (word:1.5) / [a|b] span becomes {M1}, {M2}... so the model cannot rewrite it."""
    marks = []

    def take(m):
        marks.append(m.group(0))
        return "{M%d}" % len(marks)
    return _MARKUP.sub(take, str(text or "")), marks


def unmask_markup(text, marks):
    """-> text with every mark put back, or None when the model lost or doubled one."""
    seen = [int(n) for n in _MASK.findall(text)]
    if sorted(seen) != list(range(1, len(marks) + 1)):
        return None
    return _MASK.sub(lambda m: marks[int(m.group(1)) - 1], text)


def extract_thinking(raw) -> str:
    text = str(raw or "")
    parts = re.findall(r"(?is)<think>(.*?)(?:</think>|$)", text)
    if not parts and "</think>" in text.lower():
        parts = [re.split(r"(?i)</think>", text, maxsplit=1)[0]]
    return "\n\n".join(p.strip() for p in parts if p.strip())


def clean(raw) -> str:
    """Strip what a chat model wraps around a prompt it was asked to output bare. Quotes INSIDE survive: speech is quoted on purpose."""
    text = str(raw or "")
    text = re.sub(r"(?is).*?</think>", "", text)
    text = re.sub(r"(?is)<think>.*", "", text)
    text = re.sub(r"```[a-zA-Z]*\n?", "", text).replace("```", "")
    text = re.sub(r"(?i)^\s*(here(?:'s| is)[^:\n]*:|output\s*:|prompt\s*:)\s*", "", text.strip())
    text = text.strip().strip("`").strip()
    if len(text) > 1 and text[0] in "\"'“" and text[-1] in "\"'”":
        text = text[1:-1].strip()
    return text.strip()


def trim_runaway(text, max_length=None):
    """Cut a prompt that never ended: by repetition first, length second. -> (text, False | "repeat" | "length")."""
    text = str(text or "").strip()
    if not text:
        return text, False
    sentences = re.split(r"(?<=[.!?])\s+", text)
    seen = {}
    for i, s in enumerate(sentences):
        key = " ".join(s.lower().split())
        if len(key) < 12:
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= REPEAT_LIMIT:
            kept = " ".join(sentences[:i]).strip()
            if kept:
                return kept, "repeat"
    if max_length is None:
        return text, False
    cap = max(64, int(max_length) * CHARS_PER_TOKEN)
    if len(text) <= cap:
        return text, False
    head = text[:cap]
    cut = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if cut > cap // 4:
        return head[:cut + 1].strip(), "length"
    return head.rsplit(" ", 1)[0].strip(), "length"


def usable(text) -> bool:
    visible = "".join(text.split())
    return bool(re.search(r"[^\W\d_]{2,}", text)) and sum(c.isalpha() for c in visible) >= len(visible) // 4


def finish(raw, original, marks, max_length):
    """What the model wrote -> (prompt, note, ok). On any problem the ORIGINAL comes back and the note says why."""
    cleaned = clean(raw)
    out, overran = trim_runaway(cleaned, max_length)
    note = ""
    if overran == "repeat":
        note = "; the model repeated itself instead of stopping and was cut at a sentence"
    elif overran:
        note = "; the answer reached the Max tokens setting and was cut there"
    if not out:
        return original, "the model returned nothing; prompt unchanged", False
    if not usable(out):
        return original, f"the model wrote no usable words ({out[:20]!r}); prompt unchanged. It may not be a chat model", False
    if marks:
        back = unmask_markup(out, marks)
        if back is None:
            return original, "the model changed the (word:1.5) / [a|b] marks in the prompt; prompt unchanged", False
        out = back
    return out, note, True
