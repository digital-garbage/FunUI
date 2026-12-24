"""Phrases from the user's own prompts, as ideas for this prompt and later ones.

A prompt is cut into short pieces: things ("a paper boat"), actions ("opens the window") camera moves and looks ("has round
glasses", "looks shy"). Sounds come
from the soundscape. A clause that fits none of these is kept as it is. Names and spoken lines stay out. The words are kept in a text file in the Taste key's folder; an exported key holds
ratings only.
"""
import hashlib
import json
import logging
import re

from . import phrases

log = logging.getLogger(__name__)

LONGEST = 8                      # words in a short fragment
MAX_CHARS = 384                  # a complete sentence can be longer
AHEAD = 3                        # how many later actions of a prompt an action is known to come before
SAME_SCENE = .7                 # two prompts with this share of pieces in common are versions of one
OFTEN = 3                        # prompts after which an order counts no more, so running one prompt again and again proves nothing
SAID = 48                        # pieces of a clip's own prompt noted beside its rating

QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”|«[^»]*»|„[^“”]*[“”]")
SUBJECT = re.compile(r"<\s*[A-Za-z]+\s*\d*\s*>")
SECTION = re.compile(r"(?:^|(?<=[\s.!?;]))(\[\s*shot[^\]]*\]|(?:shot|scene)\s*\d+|subjects?(?:\s+definitions?)?|characters?|summary|prompt|soundscape|sounds?|audio|music|dialogue|speech|style|camera|setting|location)"
                     r"\s*(?::|(?<=\]))", re.I)
LOOKS = re.compile(r"subject|character", re.I)
SOUND = re.compile(r"sound|audio|music", re.I)
SPEECH = re.compile(r"dialogue|speech", re.I)
SENTENCE = re.compile(r"[.!?\n]+")
CLAUSE = re.compile(r"[,;:()|]|\s[-–—]+\s|\b(?:while|as|and|then|but|before|after|until|when|that|who|which|where|so|because|or)\b", re.I)
CAMERA = re.compile(r"\b(?:camera|close-?ups?|shots?|zoom\w*|focus|angle|lens|slow motion|time-?lapse|point of view|bird'?s-eye|depth of field|push(?:es)?[- ]in|pull(?:s)?[- ]back|dolly|handheld|tracking)\b", re.I)
SLOW = re.compile(r"\bin (?:extreme )?slow motion\b", re.I)
TO_CAMERA = re.compile(r"\b(?:to|into|at|towards?|from) the camera\b", re.I)
LINK = "in on at of to from with without into onto over under above below behind beside near next between through across along around against inside outside toward towards by for off up down out about during past upon one some another".split()
LEADING = re.compile(r"^(?:(?:the|a|an|this|that|another|both|two|three|his|her|their)\s+(?:\w+\s+){0,2}?(?:man|woman|person|boy|girl|dog|cat|child|people|friends|subject|character)s?|he|she|they|it|we|i|you|both|everyone|someone)\b\s*", re.I)
ACTOR = re.compile(r"^(?:an?)\s+((?:(?!(?:of|" + "|".join(LINK) + r")\b)[a-z'-]+\s+){1,3}?)(?=[a-z]+[^su\W]s\b)", re.I)          # "a wizard | opens a book"
PERSON = re.compile(r"(?<![a-z'-])(?!(?:water|river|flower|tower|shower|paper|newspaper|wallpaper|letter|pier|corner|border|computer|printer|counter|center|theater|power|fire|"
                    r"summer|winter|weather|feather|leather|silver|copper|ladder|door|floor|mirror|color|motor|tractor|elevator|escalator|refrigerator|monitor|projector|radiator|chandelier|helicopter|"
                    r"container|drawer|blender|toaster|trailer|scooter|cooler|heater|lighter|butter|pepper|burger|spider|tiger|finger|shoulder|hammer|poster|banner|folder|sweater|harbor|meteor|crater|glacier|number|layer|anchor|vapor|armor|decor|interior|exterior)$)[a-z'-]*(?:man|woman|person|girl|boy|guy|lady|crowd|couple|group|friend|king|queen|chef|knight|soldier|er|or|ist|ian|naut)$", re.I)
STATE = re.compile(r"^(?:is|are|was|were|has|have|had|be|been|being|can|will|would|does|do|not|there|seems?|appears?|looks? like|wears?|wearing)\b", re.I)
VERB = re.compile(r"^(?:(?:\w+ly|then|now|just|still|even|also) ){0,2}(?:(?:is|are|starts|begins|stops|keeps|continues|goes|comes)|[a-z]+s\b(?!\s+[a-z]+ing\b))\b")
LOOSE = {"in", "out", "up", "down", "off", "around", "away"}            # may end an act or a camera move: "looks up", "moves in"
NOUN = re.compile(r"(?:light|pac|sett|feel|mean|build|rail|ceil|paint|\br|\bk|str|even|morn|wedd|cloth|lightn|draw|\bw|spr|swimm|land|cross)ing$")
WORN = re.compile(r"\b(?:dress|shirt|t-shirt|coat|jacket|hat|cap|scarf|gloves?|boots?|shoes?|sneakers|sandals|jeans|trousers|pants|shorts|skirt|suit|blouse|blazer|sweater|hoodie|uniform|apron|robe|gown|clothes|outfit|masks?|glasses|sunglasses|necklace|earrings?|bracelet|wristwatch|belt|tie|helmet|armor|crown|cloak"
                  r"|beard|mustache|hair|braids?|ponytail|bun|tattoos?|freckles|scars?|eyes|lips|lipstick|makeup|nails|skin|stockings|socks|heels|bikini|swimsuit|lingerie|underwear|bra|panties|corset|choker)$")
PARTS = re.compile(r"([,;:()]|\b(?:and|but|with|in|has|have|wears?|wearing|dressed|carr(?:ies|ying)|holds?|holding|who|that|which|of|around|on|over|under|at)\b)", re.I)
FILLER = re.compile(r"very|quite|rather|always|slightly|his|her|their|its|the|two|both|also", re.I)
TRAIT = re.compile(r"\w+(?:ful|ous|ive|less|ent|ant|ish|uine)|tall|short|slim|slender|thin|muscular|athletic|strong|curvy|chubby|fat|pale|tanned|tan|dark-skinned|beautiful|handsome|pretty|cute|elegant|sexy|seductive|shy|calm|quiet|loud|proud|happy|sad|angry|tired|sleepy|bored|nervous|lonely|friendly|kind|gentle|cold|warm|wild|brave|clumsy|lazy|dirty|messy|wet|sweaty|bald|bearded|rich|poor|stern|strict|cheerful|playful|bold|smug|grumpy|moody|scared|worried|relaxed|exhausted|excited|determined|focused|cocky|flirty|cool|busy|weary|heroic|romantic|energetic|charismatic|melancholic", re.I)
AGE = re.compile(r"young\w*|old\w*|elderly|little|small|tiny|petite|childish|childlike|youthful|innocent|aged|other|same|single|first|second|male|female", re.I)
OWNERS = ("a", "an", "the", "his", "her", "their", "its", "him", "them", "it", "someone", "someone's", "each", "he", "she", "they")
SPOTS = set("left right other same end top bottom middle front back first last two three both camera subject viewer frame center distance rest whole morning evening night afternoon day place light memory room world air sky sun".split())
DOING = re.compile(r"(?:(?P<before>[^\W\d_]+)\s+)?\b(?P<act>(?!(?:during|evening|morning|something|nothing|anything|everything|being|having|wearing|holding on)\b)[a-z]{2,}ing)\b(?=\s*$|\s+(?P<next>[a-z']+))", re.I)
HELD = re.compile(r"^(?:in|with|on|of|at|from)\s+(?:\w+\s+){1,4}?(?=(?:\w+ly\s+)?[a-z]+[^su\W]s\b)", re.I)       # "the woman | in the red dress | opens"
SPLIT_TRAITS = re.compile(r"\b(an?|the|his|her|their|with|in)\s+((?:slow|soft|warm|cold|cool|dark|bright|deep|long|low|wide|big|small|old|new|hot|loud|wild|thin|thick|tight|loose|rough|smooth|heavy|round|sharp|white|black|red|blue|green|[a-z-]+(?:y|ful|ous|ive|less|ent|ant|ish|ed|ing|al|ic)))\b,\s+(?!(?:an?|the|his|her|their|and|then|while|he|she|they|it|with|in|on)\b|[a-z]+(?:[^su\W]s|ing|ly)\b)(?=[a-z-]+\s+[a-z])", re.I)
EMPTY = {"says", "speaks", "cuts", "shows", "becomes", "his", "its", "this", "always", "perhaps", "sometimes"}
VAGUE = set("moment while second minute bit lot few way time side part kind sort piece number look sense feeling view image video clip scene blur sad".split())
BARE = {"mood", "tone", "atmosphere", "style"}                            # an idea only with a word that says which
YOUNG = re.compile(r"\b(?:child(?:ren|hood)?|kids?|boys?|girls?|bab(?:y|ies)|toddlers?|infants?|teen\w*|minors?|school(?:boy|girl)s?|(?:grand)?(?:son|daughter)s?|(?:[1-9]|1[0-7])[- ]years?[- ]old|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)[- ]years?[- ]old|(?:about|of) (?:\w+ )?(?:five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen) years)\b", re.I)


REFUSED = re.compile(r"^\W*(?:(?:i['’]?m|i am)?\s*(?:very |so )?sorry\b.{0,120}?\b(?:can(?:no|['’])?t|unable|won['’]?t|not able)\b|(?:i|we) (?:can(?:no|['’])?t|won['’]?t"
                     r"|(?:am|are) (?:unable|not able)) (?:to )?(?:help|assist|comply|fulfil|provide|create|generate|write|do that)|as an ai\b)", re.I | re.S)


def about_children(text):
    """Pieces that name children are not kept, and a prompt about children gets no pieces of other prompts."""
    return bool(YOUNG.search(text))


def _names(text):
    """-> (words written with a capital inside a sentence, the first word of each described subject)."""
    found, known = set(re.findall(r"(?<=[a-z,] )([A-Z][a-z]+)\b", text)), set()
    for label, part in _sections(text):
        if LOOKS.search(label):
            known |= set(re.findall(r"(?:^|[.;\n]\s*|\band\s+)([A-Z][a-z]+)(?=\s*[,:(]|\s+is\b)", part.strip()))
    known |= set(re.findall(r"\bSubject is ([A-Z][a-z]+)\b", text)) | {n for n in found if re.search(rf"\b{n}\s+(?:\w+ly\s+)?[a-z]+s\b", text)}
    return found - {"I", "Shot", "Subject"} - known, known - {"Subject", "A", "An", "The", "Shot"}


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


def _alone(act):
    """"" for an act that says nothing without its own video ("turns it over")."""
    return "" if {"it", "them", "its"} & set(act.split()) else act


def _action(rest):
    """The act a clause is about, cut before its second detail: "opens the window with one hand" -> "opens the window"."""
    words, out, links = rest.split(), [], 0
    for w in words:
        if w.lower() in LINK and w.lower() != "of" and len(out) > 1:
            links += 1
            if links > 1 or len(out) >= 4:
                break
        out.append(w)
        if len(out) == LONGEST:
            break
    return _clean(out, loose=True)


def _looks(text, names):
    """[(kind, phrase)] a description says about its subject: "a tall woman with a red scarf and round glasses" -> looks tall, has a red scarf,
    has round glasses. A subject that is a thing or an animal is a thing for other videos. Of a child nothing is taken, and age is nobody's trait."""
    if about_children(text):
        return []
    out, owns = [], False                                       # owns: the subject itself is named, what follows belongs to it
    for i, part in enumerate(PARTS.split(SUBJECT.sub(" ", text))):
        if i % 2:
            owns = owns or part.lower() not in (",", ";", ":", "(", ")", "and", "but")
            continue
        words = [w for w in part.split() if w not in names and not FILLER.fullmatch(w)]
        state = bool(words) and words[0].lower() in ("is", "are", "looks", "seems")
        words = words[1:] if state else words
        article = bool(words) and words[0].lower() in ("a", "an")
        core = [w.lower() for w in (words[1:] if article else words)]
        while len(core) > 1 and core[-1].endswith("ed"):         # "an apron covered (in flour)"
            core.pop()
        if not core or len(core) > 5 or not all(re.fullmatch(r"[a-z][a-z'-]*", w) for w in core):
            continue
        worn, thing = WORN.search(core[-1]), ("an " if core[0][0] in "aeiou" else "a ") * article + " ".join(core)
        if worn or article and owns and not PERSON.search(core[-1]):
            out.append(("look", "has " + thing))
        elif state or article and PERSON.search(core[-1]):
            out += [("look", f"looks {w}") for w in (core[:-1] if article else core) if TRAIT.fullmatch(w) and not AGE.fullmatch(w)]
        elif article and not owns and len(core) > 1:
            out.append(("scene", thing))
    return out


def _things(text, starts):
    """[thing] in a clause: with an article ("a paper boat", "the window"), or described after "in", "with" and the like ("dusty steps").
    starts: the clause has no subject and no act, so its first words are a thing too ("warm golden light")."""
    words, out, at = text.split(), [], 0
    while at < len(words):
        w = words[at].lower()
        article = w if w in ("a", "an", "the") else ""
        if not article and not (w in LINK and w not in ("of", "as", "like")) and not (at == 0 and starts):
            at += 1
            continue
        begin = at if at == 0 and starts and not article and w not in LINK else at + 1
        got, end = [], begin
        for w in (x.lower().strip("'") for x in words[begin:begin + 6]):
            after = got[-1:] == ["of"]
            if w in (*LINK, *OWNERS) and not (w == "of" and got) or w.endswith("ly") or got and not after and w.endswith("ing") and not NOUN.search(w):
                break
            many = re.search(r"[^su]s$", w) and got and not after
            if many and (article in ("a", "an") or article and at == 0):         # "a lamp | swings"
                break
            got.append(w)
            end += 1
            if many or after or len(got) == 4 and w != "of":
                break
        at = max(end, at + 1)
        while got and (got[-1] in LINK or len(got) > 1 and got[-1] in ("early", "late", "alone")):
            got.pop()
        if not got or TRAIT.fullmatch(got[-1]) or {got[0], got[-1]} & VAGUE or got[0] in BARE or not all(re.fullmatch(r"[^\W\d_][^\W\d_'-]*(?:-[^\W\d_]+)*", w) for w in got):
            continue
        if article in ("a", "an"):
            out.append(("an " if got[0][0] in "aeiou" else "a ") + " ".join(got))
        elif PERSON.search(got[-1]) and len(got) < 3 or got[0] in ("people", "everybody", "everyone", "both", "nothing", "someone", "something", "each", "one", "slow"):
            continue
        elif article:
            if got[-1] not in SPOTS and got[0] not in SPOTS:
                out.append("the " + " ".join(got))
        elif len(got) > 1 and not got[-1].endswith("ed"):
            out.append(" ".join(got))
    return out


def _sentence(text, names):
    """Keep a complete description alongside its pieces. Leave dialogue, names,
    placeholders, negative instructions and ambiguous fragments out."""
    text = " ".join(text.split())
    if not text or len(text) >= MAX_CHARS:
        return
    if not re.fullmatch(r"[a-zA-Z][^\W\d_]*(?:[,;]? [^\W\d_'-][^\W\d_'-]*(?:['-][^\W\d_]+)*)+", text):
        return
    if any(w[0].isupper() or w in names for w in text.split()[1:]):
        return
    if re.search(r"\b(?:no|never|not|without|avoid|exclude|says?|speaks?|asks?|replies|shouts?|whispers?)\b|n't\b", text, re.I):
        return
    lead = LEADING.match(text) or ACTOR.match(text)
    if not lead:
        return
    # Short object descriptions already have a subject and an action in the
    # dictionary. Keep their longer context when a fragment would lose it.
    if lead.re is ACTOR and len(text.split()) <= LONGEST and not CLAUSE.search(text):
        return
    rest = text[lead.end():].strip()
    if not rest or not VERB.match(rest) or STATE.match(rest) and not re.match(r"(?:is|are) \w+ing\b", rest):
        return
    return ("camera" if CAMERA.search(TO_CAMERA.sub("", text)) else "action", text.lower() + ".")


def cut(prompt):
    """-> [(kind, phrase)] of one prompt, without doubles."""
    if REFUSED.search(prompt or ""):                                           # the enhancer said no; that is not a prompt to learn from
        return []
    text = QUOTED.sub(". ", prompt or "")
    text = re.sub(r"\[[^\]|]*\|[^\]]*\]", ". ", text)                              # [a|b] swaps, not one idea
    names, known = _names(SUBJECT.sub("Subject", text))
    if known:                                                                      # a described subject may be written by its name
        text = re.sub(r"\b(?:" + "|".join(sorted(known)) + r")\b", "<Subject 9>", text)
    found, sentences, young = {}, {}, about_children(text)

    def keep(kind, phrase):
        words = phrase.split()
        if kind == "look" and young or not words or len(words) > LONGEST or not re.fullmatch(r"[^\W\d_][^\d_<>\[\]{}|*/\\@#=+]*", phrase) or sum(map(str.isalpha, phrase)) < 4:
            return
        if about_children(phrase):
            return
        found.setdefault(phrase.lower(), kind)

    for label, part in _sections(text):
        if SPEECH.search(label):
            continue
        if SOUND.search(label):
            for told in re.split(r"[,;:.!?\n()|]|\b(?:and|then|while|but)\b", SUBJECT.sub("someone", part)):
                words = [w.lower() for w in told.split()]
                if words and words[0] not in ("no", "without", "none"):
                    if words[0] in ("the", "his", "her", "their", "its"):
                        words = words[1:]
                    keep("sound", _clean(words[:LONGEST]))
            continue
        for sentence in SENTENCE.split(part):
            if not young and not LOOKS.search(label) and text == prompt:
                full = _sentence(sentence, names)
                if full:
                    sentences.setdefault(full[1], full[0])
            sentence = re.sub(r"\bat\s+[\d:.]+,?|\([^)]*:[\d.]+\)", " ", sentence, flags=re.I).strip()
            sentence = SPLIT_TRAITS.sub(r"\1 \2 ", sentence)                        # "a slow, soft light" is one thing
            if LOOKS.search(label) or re.match(r"<[^>]*>\s*(?:,|is an?\b|has\b|wears\b)", sentence, re.I):
                for told in _looks(sentence, names):
                    keep(*told)
                continue
            chain = False                                                        # a second act of the same subject has no subject of its own
            for clause in CLAUSE.split(sentence):
                clause = " ".join(clause.split())
                if not clause:
                    continue
                before_it = len(found)
                slowed = SLOW.search(clause)
                if slowed and len(clause.split()) > 4:                            # the clause is about what happens so slowly
                    keep("camera", "the scene is in slow motion")
                    clause = " ".join(SLOW.sub(" ", clause).split())
                if CAMERA.search(TO_CAMERA.sub("", clause)):
                    moved = _clean(SUBJECT.sub("the subject", clause).split(), loose=True)
                    keep("camera", moved[0].lower() + moved[1:] if moved else "")
                    continue
                lead = SUBJECT.match(clause) or LEADING.match(clause) or ACTOR.match(clause)
                actor = lead if lead and lead.re is ACTOR and not PERSON.search(lead[1].strip()) else None
                rest = clause[lead.end():].strip() if lead else clause
                owned = rest.startswith("'s")                                    # "her hand | slides", not an act of the subject
                rest = SUBJECT.sub("someone", HELD.sub("", rest) if lead else rest)
                rest = re.sub(r"^(?:is|are)\s+(?=\w+ing\b)", "is ", rest)
                acts = not owned and VERB.match(rest) and (re.match(r"is \w+ing\b", rest) or not STATE.match(rest)) and rest.split()[0] not in EMPTY and " of " not in " ".join(rest.split()[:3])
                acts = bool(acts and (lead or chain))
                if acts:
                    keep("action", _alone(_action(rest)))
                chain = bool(chain or lead)
                if lead and not owned and STATE.match(rest) and not re.match(r"is \w+ing\b", rest):          # "she wears a hat", "he is calm"
                    for told in _looks(rest, names):
                        keep(*told)
                    continue
                for doing in DOING.finditer(rest):
                    before, after = (doing["before"] or "").lower(), (doing["next"] or "").lower()
                    if NOUN.search(doing["act"]) or before in ("a", "an", "the", "is", "are", "of", *OWNERS[3:6]) or after and after not in (*LINK, *OWNERS, "softly", "slowly"):
                        continue
                    if before and not after:                                    # "slow pacing"
                        continue
                    keep("action", _alone("is " + _action(rest[doing.start("act"):])))
                whole = clause if actor else rest
                for thing in _things(SUBJECT.sub("someone", whole), not lead and not acts and len(whole.split()) < 5):
                    keep(*(("look", "has " + thing.removeprefix("the ")) if WORN.search(thing) and not re.match(r"(?:two|three|four|five|six|many|several)\b", thing) else ("scene", thing)))
                if len(found) == before_it and len(rest.split()) > (0 if lead else 1) and not rest.startswith("'s") and rest.split()[-1].lower() not in EMPTY and not owned:
                    whole = _clean(rest.split()[:LONGEST], loose=True)           # nothing known in it: the clause itself is the idea
                    keep("action" if lead or chain else "scene", _alone(whole[0].lower() + whole[1:] if whole else ""))
    found.update(sentences)
    return [(kind, phrase) for phrase, kind in found.items()]


def shortcut_groups():
    """Read enabled replacement text without expanding triggers or advancing the revolver.
    Return one group per shortcut for fair sampling, and one per replacement for
    associations. Alternative replacements do not occur together.
    """
    from core import shortcuts
    groups, scenes = [], []
    for item in shortcuts.listing():
        if not item.enabled:
            continue
        pieces = {}
        for text in item.replacements:
            text = text.strip()
            if not text or about_children(text):
                continue
            # Let the usual noun filter screen standalone words, then keep their original form.
            standalone = bool(re.fullmatch(r"[^\W\d_]{4,}", text) and text.islower() and text not in EMPTY)
            scene = {}
            for kind, phrase in cut("a " + text if standalone else text):
                if standalone and kind == "scene":
                    phrase = text
                if len(phrase) <= MAX_CHARS:
                    pieces.setdefault(phrase, kind)
                    scene.setdefault(phrase, kind)
            if len(scene) > 1:
                scenes.append([[kind, p] for p, kind in scene.items()])
        if pieces:
            groups.append([[kind, p] for p, kind in pieces.items()])
    return groups, scenes


def missing(rows, targets, prompt, said):
    """The pieces of this prompt that hold a word the ratings of it marked as missing: [[kind, phrase]]. targets: the marked words still not settled, as numbers."""
    marked = {k for r in rows for k in (r.get("marks") or {}).get("words", [])}
    out = []
    for word in dict.fromkeys(re.findall(r"[^\W\d_]+", QUOTED.sub(" ", prompt or ""))):
        number = int.from_bytes(hashlib.blake2b(word.casefold().encode(), digest_size=7).digest(), "big")
        if number not in marked or number not in targets:
            continue
        held = [[k, p] for k, p in said if word.casefold() in re.findall(r"[^\W\d_]+", p.casefold())]
        if held:
            out.append(min(held, key=lambda x: len(x[1])))
        elif len(word) > 3 and word.islower() and not about_children(word):
            out.append(["scene", word])
    return [x for i, x in enumerate(out) if x not in out[:i]]


def digest(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def _file(taste):
    from client import taste as store
    return store._dir(taste.key) / "attention_steering.phrases.json"


def read(taste):
    """[[kind, phrase]] of earlier prompts, the latest last."""
    try:
        held = json.loads(_file(taste).read_text(encoding="utf-8"))
        return [[k, p] for k, p in held if k in phrases.KINDS and isinstance(p, str)]
    except (OSError, ValueError, TypeError):
        return []


def pairs(keys):
    """What comes before what in a sequence of actions, for neighbours up to AHEAD apart."""
    return [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:i + 1 + AHEAD] if a != b]


def order(taste):
    """{(number, number): in how many prompts the first action came before the second}, at most OFTEN."""
    try:
        return {(int(a), int(b)): int(n) for a, b, n in json.loads(_file(taste).with_name("attention_steering.order.json").read_text(encoding="utf-8"))}
    except (OSError, ValueError, TypeError):
        return {}


def scenes(taste):
    """The phrase numbers of each prompt, the latest last: what was mentioned together."""
    try:
        return [[int(k) for k in s] for s in json.loads(_file(taste).with_name("attention_steering.scenes.json").read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        return []


def with_scene(held, keys):
    """The scenes with this one at the end. A prompt that was hardly changed takes the place of its earlier version, so reruns do not count as a habit."""
    new = set(keys)
    if len(new) < 2:
        return held
    return [s for s in held if len(new & set(s)) < SAME_SCENE * len(new | set(s))] + [sorted(new)]


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def learn(taste, prompt):
    """Add this prompt's pieces and -> (the pieces of other prompts, this prompt's own)."""
    held, own = read(taste), cut(prompt)
    mine = {p for _, p in own}
    others = [[k, p] for k, p in held if p not in mine]
    if own and not taste.frozen:
        path = _file(taste)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_name("attention_steering.words.json").unlink(missing_ok=True)          # cut by older rules, some of them half phrases
            _write(path, others + [list(x) for x in own])
            found = pairs([phrases.key(p) for k, p in own if k == "action" and not p.endswith(".")])
            if found:
                known = order(taste)
                known.update({x: min(OFTEN, known.get(x, 0) + 1) for x in found})
                _write(path.with_name("attention_steering.order.json"), [[a, b, n] for (a, b), n in known.items()])
            if not about_children(prompt):
                _write(path.with_name("attention_steering.scenes.json"), with_scene(scenes(taste), [phrases.key(p) for _, p in own]))
        except OSError as exc:                                                 # the run is worth more than its pieces
            log.warning("could not keep the phrases of this prompt: %s", exc)
    return others, own


def numbers(pieces, before=()):
    """The phrase numbers of a clip's own prompt, always SAID of them, filled up with zeros. before: numbers that are already known."""
    import numpy as np
    out = np.zeros(SAID, dtype=np.int64)
    held = list(dict.fromkeys([*before, *(phrases.key(p) for _, p in pieces)]))[:SAID]
    out[:len(held)] = held
    return out
