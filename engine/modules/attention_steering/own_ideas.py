"""Phrases from the user's own prompts, as further ideas beside the built-in list (phrases.py).

A prompt is cut into short pieces: things ("a paper boat"), actions ("opens the window") and camera moves. What a subject looks like, names and
spoken lines stay out, because they belong to one video only. The words are kept in a text file in the Taste key's folder; an exported key holds
ratings only. A piece is offered to later prompts, never to the one it came from.
"""
import json
import logging
import re

from . import phrases

log = logging.getLogger(__name__)

LIMIT = 400                      # pieces kept, the latest prompts first
LONGEST = 8                      # words in one piece
SAID = 48                        # pieces of a clip's own prompt noted beside its rating

QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”|«[^»]*»|„[^“”]*[“”]")
SUBJECT = re.compile(r"<\s*[A-Za-z]+\s*\d*\s*>")
SECTION = re.compile(r"(?:^|(?<=[\s.!?;]))(\[\s*shot[^\]]*\]|(?:shot|scene)\s*\d+|subjects?(?:\s+definitions?)?|characters?|summary|prompt|soundscape|sounds?|audio|music|dialogue|speech|style|camera|setting|location)"
                     r"\s*(?::|(?<=\]))", re.I)
LOOKS_OR_SOUND = re.compile(r"subject|character|sound|audio|music|dialogue|speech", re.I)
SENTENCE = re.compile(r"[.!?\n]+")
CLAUSE = re.compile(r"[,;:()|]|\s[-–—]+\s|\b(?:while|as|and|then|but|before|after|until|when|that|who|which|where|so|because|or)\b", re.I)
CAMERA = re.compile(r"\b(?:camera|close-?up|shot|zoom\w*|focus|angle|lens|slow motion|time-?lapse|point of view|bird'?s-eye|depth of field|push(?:es)?[- ]in|pull(?:s)?[- ]back|dolly|handheld|tracking)\b", re.I)
TO_CAMERA = re.compile(r"\b(?:to|into|at|towards?|from) the camera\b", re.I)
LINK = "in on at of to from with without into onto over under above below behind beside near next between through across along around against inside outside toward towards by for off up down out about during past upon".split()
LEADING = re.compile(r"^(?:(?:the|a|an|this|that|another|both|his|her|their)\s+(?:\w+\s+){0,2}?(?:man|woman|person|boy|girl|dog|cat|child|people|friends|subject|character)s?|he|she|they|it|we|i|you|both|everyone|someone)\b\s*", re.I)
ACTOR = re.compile(r"^(?:an?)\s+((?:(?!(?:of|" + "|".join(LINK) + r")\b)[a-z'-]+\s+){1,3}?)(?=[a-z]+[^su\W]s\b)", re.I)          # "a wizard | opens a book"
PERSON = re.compile(r"(?:man|woman|person|girl|boy|guy|lady|crowd|couple|group|friend|king|queen|chef|knight|soldier|er|or|ist|ian|naut)$", re.I)
STATE = re.compile(r"^(?:is|are|was|were|has|have|had|be|been|being|can|will|would|does|do|not|there|seems?|appears?|looks? like|wears?|wearing)\b", re.I)
VERB = re.compile(r"^(?:slowly |quickly |suddenly |gently |carefully |quietly |softly |calmly )?[a-z]+s\b")
A_THING = re.compile(r"\b(?:a|an)\s+(?=((?:[a-z][a-z'-]*\s+){0,3}[a-z][a-z'-]*))")
LOOSE = {"in", "out", "up", "down", "off", "around", "away"}            # may end an act or a camera move: "looks up", "moves in"
NOUN = re.compile(r"(?:build|rail|ceil|paint|\br|\bk|str|even|morn|wedd|cloth|lightn|draw|\bw|spr|swimm|land|cross)ing$")
EMPTY = {"says", "speaks", "cuts", "shows", "becomes", "his", "its", "this", "always", "perhaps", "sometimes"}
VAGUE = set("moment while second minute bit lot few way time side part kind sort piece number look sense feeling view image video clip scene mood tone atmosphere style blur sad".split())
YOUNG = re.compile(r"\b(?:child(?:ren|hood)?|kids?|boys?|girls?|bab(?:y|ies)|toddlers?|infants?|teen\w*|minors?|school(?:boy|girl)s?|(?:grand)?(?:son|daughter)s?|(?:[1-9]|1[0-7])[- ]years?[- ]old|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)[- ]years?[- ]old|(?:about|of) (?:\w+ )?(?:five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen) years)\b", re.I)


def about_children(text):
    """Pieces that name children are not kept, and a prompt about children gets no pieces of other prompts."""
    return bool(YOUNG.search(text))


def _names(text):
    """Words written with a capital inside a sentence, and the first word of each described subject."""
    found = set(re.findall(r"(?<=[a-z,] )([A-Z][a-z]+)\b", text))
    for label, part in _sections(text):
        if LOOKS_OR_SOUND.search(label):
            found |= {m for m in re.findall(r"(?:^|[.;\n]\s*)([A-Z][a-z]+)(?=\s*[,:(]|\s+is\b)", part.strip())}
    return found - {"I", "Shot", "Subject"}


def _sections(text):
    """[(label, text)]; the text before the first label has none."""
    marks = list(SECTION.finditer(text))
    out = [("", text[:marks[0].start()] if marks else text)]
    for m, after in zip(marks, [*marks[1:], None]):
        out.append((m[1], text[m.end():after.start() if after else len(text)]))
    return out


def _clean(words, loose=False):
    text = " ".join(words).strip(" '-")
    while text.split() and not (loose and text.split()[-1].lower() in LOOSE) and text.split()[-1].lower() in (*LINK, "early", "late", "alone", "a", "an", "the", "his", "her", "their", "its", "very", "more", "one"):
        text = text.rsplit(None, 1)[0] if " " in text else ""
    return text


def _action(rest):
    """The act a clause is about, cut before its second detail: "opens the window with one hand" -> "opens the window"."""
    words, out, links = rest.split(), [], 0
    for w in words:
        if w.lower() in LINK and len(out) > 1:
            links += 1
            if links > 1 or len(out) >= 4:
                break
        out.append(w)
        if len(out) == LONGEST:
            break
    return _clean(out, loose=True)


def cut(prompt):
    """-> [(kind, phrase)] of one prompt, without doubles."""
    text = QUOTED.sub(". ", prompt or "")
    text = re.sub(r"\[[^\]|]*\|[^\]]*\]", ". ", text)                              # [a|b] swaps, not one idea
    names = _names(SUBJECT.sub("Subject", text))
    found = {}

    def keep(kind, phrase):
        words = phrase.split()
        if not words or len(words) > LONGEST or not re.fullmatch(r"[^\W\d_][^\d_<>\[\]{}|*/\\@#=+]*", phrase) or sum(map(str.isalpha, phrase)) < 4:
            return
        if any(w.strip("',").removesuffix("'s") in names for w in words) or about_children(phrase):
            return
        found.setdefault(phrase.lower(), kind)

    for label, part in _sections(text):
        if LOOKS_OR_SOUND.search(label):
            continue
        for sentence in SENTENCE.split(part):
            sentence = re.sub(r"\bat\s+[\d:.]+,?|\([^)]*:[\d.]+\)", " ", sentence, flags=re.I).strip()
            if re.match(r"<[^>]*>\s*(?:,|is an?\b|has\b|wears\b|are\b)", sentence, re.I):         # what a subject looks like
                continue
            chain = False                                                        # a second act of the same subject has no subject of its own
            for clause in CLAUSE.split(sentence):
                clause = " ".join(clause.split())
                if not clause:
                    continue
                if CAMERA.search(TO_CAMERA.sub("", clause)):
                    moved = _clean(SUBJECT.sub("the subject", clause).split(), loose=True)
                    keep("camera", moved[0].lower() + moved[1:] if moved else "")
                    continue
                own = SUBJECT.match(clause)
                first = clause.split()[0].removesuffix("'s")
                lead = own or (re.match(r"\S+\s*", clause) if first in names and not clause.split()[0].endswith("'s") else None) or LEADING.match(clause)
                actor = None if lead else ACTOR.match(clause)
                lead = lead or actor
                rest = clause[lead.end():].strip() if lead else clause
                if SUBJECT.search(rest) or rest.startswith("'s"):
                    continue
                rest = re.sub(r"^(?:is|are)\s+(?=\w+ing\b)", "is ", rest)
                acts = VERB.match(rest) and (re.match(r"is \w+ing\b", rest) or not STATE.match(rest)) and rest.split()[0] not in EMPTY and " of " not in " ".join(rest.split()[:3])
                if (lead or chain) and acts:
                    act = _action(rest)
                    if not {"it", "them", "its"} & set(act.split()):                     # says nothing without its own video
                        keep("action", act)
                chain = bool(chain or lead)
                if lead and STATE.match(rest) and not rest.startswith("is "):              # "she wears a hat"
                    continue
                for thing in A_THING.findall(rest if lead and not (actor and not PERSON.search(actor[1].strip())) else clause[0].lower() + clause[1:]):
                    words = []
                    for w in thing.split():
                        after = words[-1:] == ["of"]
                        if w in (*LINK, "a", "an", "the", "his", "her", "their") and w != "of" or words and not after and (w.endswith("ly") or w.endswith("ing") and not NOUN.search(w) or re.search(r"[^su]s$", w)):
                            break
                        words.append(w)
                    thing = _clean(words)
                    if thing and not {thing.split()[0], thing.split()[-1]} & VAGUE:
                        keep("scene", ("an " if thing[0] in "aeiou" else "a ") + thing)
    return [(kind, phrase) for phrase, kind in found.items()]


def _file(taste):
    from client import taste as store
    return store._dir(taste.key) / "attention_steering.words.json"


def read(taste):
    """[[kind, phrase]] of earlier prompts, the latest last."""
    try:
        held = json.loads(_file(taste).read_text(encoding="utf-8"))
        return [[k, p] for k, p in held if k in phrases.KINDS and isinstance(p, str)]
    except (OSError, ValueError, TypeError):
        return []


def learn(taste, prompt):
    """Add this prompt's pieces and -> (the pieces of other prompts, this prompt's own)."""
    held, own = read(taste), cut(prompt)
    mine = {p for _, p in own}
    others = [[k, p] for k, p in held if p not in mine]
    if own and not taste.frozen:
        path = _file(taste)
        tmp = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps((others + [list(x) for x in own])[-LIMIT:], ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:                                                 # the run is worth more than its pieces
            log.warning("could not keep the phrases of this prompt: %s", exc)
    return others[-LIMIT:], own


def numbers(pieces):
    """The phrase numbers of a clip's own prompt, always SAID of them, filled up with zeros."""
    import numpy as np
    out = np.zeros(SAID, dtype=np.int64)
    out[:min(len(pieces), SAID)] = [phrases.key(p) for _, p in pieces[:SAID]]
    return out
