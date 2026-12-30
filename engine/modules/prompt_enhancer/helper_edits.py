"""The Helper's tools for scenes, media bin files, the timeline and the project's size: what the model reads, what is checked, the line on the Allow card.

As in helper.py nothing is applied here. A call is checked against what the page sent with the request (files, timeline items, effects, what the
model in use takes), written out in one clean form, and the page makes the change (app/ui/features/helper/changes.js)."""

import re

SHOWN = 40                      # files of the media bin in one answer
MAX_TEXT = 2000
MAX_REFERENCES, MAX_GUIDES = 16, 8
KIND = {"image": "picture", "video": "video", "audio": "sound"}
USES = {"reference": "references", "first_frame": "first frame", "last_frame": "last frame", "resolution_source": "resolution source", "guide_frame": "guide frames"}
SCENE_ACTIONS = ("remove", "duplicate", "leave_out", "include", "move")
ITEM_ACTIONS = ("move", "trim", "cut", "remove", "leave_out", "include", "effect", "transition", "volume", "change_overlay")
ALIASES = {"delete": "remove", "copy": "duplicate", "exclude": "leave_out", "reorder": "move", "split": "cut", "references": "reference", "guide_frames": "guide_frame", "aspect_source": "resolution_source",
           "picture": "image", "sound": "audio", "replace": "set"}
NAMES = ("arrange_scenes", "find_media", "set_scene_media", "edit_timeline", "add_to_timeline", "set_project")
LOOK = {"x": (0, 1), "y": (0, 1), "opacity": (0, 1), "font_size": (8, 400)}


def tools(fn, reason) -> list:
    num = lambda text: {"type": "number", "description": text}        # noqa: E731
    word = lambda options, text: {"type": "string", "enum": list(options), "description": text}        # noqa: E731
    scenes = {"type": "array", "items": {"type": "integer"}, "description": "Scene numbers, from 1."}
    media = {"type": "array", "items": {"type": "string"}, "description": "File ids, as find_media gives them."}
    look = {"text": {"type": "string", "description": "The words shown."}, "x": num("Middle of the overlay, 0 (left) to 1 (right)."), "y": num("Middle of the overlay, 0 (top) to 1 (bottom)."),
            "font_size": num("Text height in pixels."), "color": {"type": "string", "description": "Text color such as #ffffff."}, "opacity": num("0 to 1.")}
    return [
        fn("arrange_scenes", "Remove, duplicate or move scenes, leave them out of Generate, or include them again. Videos already on the timeline stay where they are. A duplicate goes to the end unless after is given.",
           {"action": word(SCENE_ACTIONS, "What to do."), "scenes": scenes, "after": {"type": "integer", "description": "For move and duplicate: the scene to put them after; 0 is the very start."}, "reason": reason}, ["action", "scenes", "reason"]),
        fn("find_media", "Look up files of the media bin by words in their name or tags; an empty query lists all, newest first. Answers with each file's id, name, kind and tags. You cannot see what is in a file.",
           {"query": {"type": "string"}, "kind": word(KIND, "Only files of this kind."), "offset": {"type": "integer", "description": "How many matches to skip, for the next page."}}, ["query"]),
        fn("set_scene_media", "Set, add or remove what scenes work from: reference files, first frame, last frame, guide frames (pictures the scene passes through) or resolution source (its shape sets the scene's). "
           "Without scenes it is done for every scene, also those added later. With from_scene the same files as that scene are used instead of media.",
           {"use": word([*USES, "everything"], "What the files are used as. everything only goes with from_scene."), "how": word(("set", "add", "remove"), "set replaces what is there (the default), add keeps it, remove without media takes all of them off."),
            "media": media, "scenes": scenes, "from_scene": {"type": "integer", "description": "Copy from this scene."}, "at_seconds": num("Guide frame: when in the scene."), "strength": num("Guide frame: 0.05 to 1."), "reason": reason}, ["use", "reason"]),
        fn("edit_timeline", "Change items on the timeline, by their names in the project (V1 is a video, A1 a sound, O1 a text or picture overlay). Times are seconds on the timeline. "
           "move: start_seconds, or before (another video's name, or end) to put videos in between; at start_seconds a video replaces what it covers. trim: start_seconds, end_seconds or seconds (the new length). cut: at_seconds. "
           "effect: effect and value (value 0 turns it off); a sound only takes fade_in and fade_out. transition: blends a video into the next one, none takes it off. change_overlay: text and look of an overlay.",
           {"action": word(ITEM_ACTIONS, "What to do."), "items": {"type": "array", "items": {"type": "string"}, "description": "Names such as V1."}, "start_seconds": num("New start."), "end_seconds": num("New end."), "seconds": num("New length."),
            "before": {"type": "string"}, "at_seconds": num("Where to cut."), "effect": {"type": "string"}, "transition": {"type": "string"}, "value": num("Volume (1 is as recorded), strength of an effect, or frames of a transition."), **look, "reason": reason},
           ["action", "items", "reason"]),
        fn("add_to_timeline", "Put a file of the media bin or a new text on the timeline. A video goes to the end of Video 1, or to at_seconds (it replaces what it covers), or before another video. A picture or text lies over the video, a sound gets its own track; both start at the playhead unless at_seconds is given.",
           {"media": {"type": "string", "description": "The file's id, as find_media gives it. Leave out for a text."}, "at_seconds": num("Where it starts."), "before": {"type": "string", "description": "A video's name such as V2."},
            "seconds": num("How long a text or picture shows (3 by default)."), **look, "reason": reason}, ["reason"]),
        fn("set_project", "Set the size, the frame rate or the default scene length of the whole project.",
           {"width": num("In pixels."), "height": num("In pixels."), "frame_rate": num("Frames per second."), "clip_seconds": num("Default length of a scene."), "reason": reason}, ["reason"]),
    ]


def number(v, lo, hi):
    """`v` as a number from lo to hi, or None. A small model may write it as text."""
    try:
        v = float(v) if not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None
    return None if v is None or not lo <= v <= hi else int(v) if v == int(v) else v


def listed(v) -> list:
    return v if isinstance(v, list) else [] if v in (None, "") else [v]


def word(v) -> str:
    v = re.sub(r"[\s-]+", "_", str(v or "").strip().lower())
    return ALIASES.get(v, v)


def whole(v, lo, hi):
    n = number(v, lo, hi)
    return n if isinstance(n, int) else None


def scene_list(a, raw):
    """-> the scene numbers, once each, or None when one is no scene."""
    out = [whole(n, 1, a.scenes) for n in listed(raw)]
    return None if None in out else list(dict.fromkeys(out))


def file_line(m) -> str:
    size = f" {m['width']}x{m['height']}" if m.get("width") and m.get("height") else ""
    tags = ", ".join(map(str, m.get("tags") or []))
    return f"{m['id']}: {m.get('name') or '(no name)'} ({KIND.get(m.get('kind'), 'file')}{size}{f'; tags: {tags}' if tags else ''})"


def find_media(a, args) -> str:
    kind, words = word(args.get("kind")), re.findall(r"\w+", str(args.get("query") or "").lower())
    hay = lambda m: " ".join([str(m["id"]), str(m.get("name") or ""), *map(str, m.get("tags") or [])]).lower()        # noqa: E731
    hits = [m for m in a.media.values() if (kind not in KIND or m.get("kind") == kind) and all(w in hay(m) for w in words)]
    if not hits:
        return f"No file matches. The media bin has {len(a.media)} file(s). Try fewer words, or an empty query to list them."
    start = whole(args.get("offset"), 0, 10 ** 6) or 0
    page = hits[start:start + SHOWN]
    if not page:
        return f"{len(hits)} file(s) match, so offset {start} is past the end."
    end = start + len(page)
    return f"{len(hits)} file(s) match; showing {start + 1} to {end}." + (f" Call find_media again with offset {end} for more." if end < len(hits) else "") + "\n" + "\n".join(map(file_line, page))


def files(a, raw, kinds=None):
    """-> (the files, None) or (None, what is wrong)."""
    out = []
    for x in listed(raw):
        m = a.media.get(str(x).strip())
        if m is None:
            return None, f"Error: the media bin has no file with the id '{x}'. Call find_media and use the id it gives."
        if kinds and m.get("kind") not in kinds:
            return None, f"Error: '{m.get('name')}' is a {KIND.get(m.get('kind'), 'file')}; this takes a {' or '.join(KIND[k] for k in kinds)}."
        out.append(m)
    return list({m["id"]: m for m in out}.values()), None


def look_of(args, text_too=True):
    """What the model wrote about an overlay's words and look -> (the clean fields, an error or None)."""
    out = {}
    if args.get("text") is not None:
        if not isinstance(args["text"], str) or not args["text"].strip() or len(args["text"]) > MAX_TEXT:
            return out, f"Error: text must be the words to show, at most {MAX_TEXT} characters."
        out["text"] = args["text"].strip()
    for key, (lo, hi) in LOOK.items():
        if args.get(key) is not None:
            out[key] = number(args[key], lo, hi)
            if out[key] is None:
                return out, f"Error: {key} is a number from {lo} to {hi}."
    if args.get("color") is not None:
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(args["color"]).strip()):
            return out, "Error: color is written like #ffffff."
        out["color"] = str(args["color"]).strip().lower()
    if not text_too and any(k in out for k in ("text", "font_size", "color")):
        return out, "Error: a picture has no text, font_size or color."
    return out, None


def _arrange(a, args, out):
    out["action"], out["scenes"] = word(args.get("action")), scene_list(a, args.get("scenes"))
    if out["action"] not in SCENE_ACTIONS:
        return f"Error: action is one of {', '.join(SCENE_ACTIONS)}."
    if not out["scenes"]:
        return f"Error: scenes is a list of scene numbers from 1 to {a.scenes}."
    if out["action"] == "move" or (out["action"] == "duplicate" and args.get("after") is not None):
        out["after"] = whole(args.get("after"), 0, a.scenes)
        if out["after"] is None or (out["action"] == "move" and out["after"] in out["scenes"]):
            return f"Error: after is the scene to put them after, from 0 (the very start) to {a.scenes}, and none of the moved ones."
    return None


def _scene_media(a, args, out):
    use, how = word(args.get("use")), word(args.get("how")) or "set"
    source, every = args.get("from_scene"), args.get("scenes") in (None, [], "", "all")
    out.update(use=use, how=how)
    if use not in USES and not (use == "everything" and source is not None):
        return f"Error: use is one of {', '.join(USES)}" + (" (everything only goes with from_scene)." if use == "everything" else ".")
    if how not in ("set", "add", "remove"):
        return "Error: how is set, add or remove."
    if not every:
        out["scenes"] = scene_list(a, args["scenes"])
        if out["scenes"] is None:
            return f"Error: scenes is a list of scene numbers from 1 to {a.scenes}. Leave it out for every scene."
    if how != "remove" and use != "everything" and use not in a.takes:
        return f"Error: the model in use takes no {USES[use]}. Tell the user."
    if source is not None:
        out["from_scene"] = whole(source, 1, a.scenes)
        if how == "remove" or args.get("media"):
            return "Error: from_scene copies another scene's files, so it goes without media and not with remove."
        if out["from_scene"] is None or out.get("scenes") == [out["from_scene"]]:
            return f"Error: from_scene must be another scene, from 1 to {a.scenes}."
        return None
    kinds = None if use == "reference" else ("image", "video") if use == "resolution_source" else ("image",)
    found, err = files(a, args.get("media"), None if how == "remove" else kinds)
    if err:
        return err
    if how != "remove" and not found:
        return "Error: media is a list of file ids; call find_media first."
    if how != "remove" and len(found) > (MAX_REFERENCES if use == "reference" else MAX_GUIDES if use == "guide_frame" else 1):
        return f"Error: too many files: a scene takes {MAX_REFERENCES} references, {MAX_GUIDES} guide frames and one of the others."
    out["media"], out["names"] = [m["id"] for m in found], [str(m.get("name") or m["id"]) for m in found]
    if use == "guide_frame" and how != "remove":
        for key, (lo, hi) in {"at_seconds": (0, 600), "strength": (0.05, 1)}.items():
            if args.get(key) is not None:
                out[key] = number(args[key], lo, hi)
                if out[key] is None:
                    return f"Error: {key} is a number from {lo} to {hi}."
        if "at_seconds" in out and len(found) > 1:
            return "Error: at_seconds goes with one guide frame per call."
    return None


def _item(a, raw):
    name = str(raw or "").strip().upper()
    return name if name in a.timeline else None


def _items(a, args, out):
    raw = listed(args.get("items"))
    action, items = word(args.get("action")), [_item(a, x) for x in raw]
    there = ", ".join(a.timeline) or "nothing is on it yet"
    out.update(action=action, items=list(dict.fromkeys(items)))
    if action not in ITEM_ACTIONS:
        return f"Error: action is one of {', '.join(ITEM_ACTIONS)}."
    if not items or None in items:
        return f"Error: items is a list of names on the timeline. They are: {there}."
    kinds = {a.timeline[x]["kind"] for x in items}
    only = lambda *k: kinds <= set(k)        # noqa: E731
    time = lambda key: number(args.get(key), 0, 36000)        # noqa: E731
    if action in ("leave_out", "include", "transition") and not only("video"):
        return f"Error: {action} is for videos (V1, V2 and so on)."
    if action == "move":
        if args.get("before") not in (None, ""):
            to = "end" if word(args["before"]) == "end" else _item(a, args["before"])
            if not only("video") or to is None or to in items or (to != "end" and a.timeline[to]["kind"] != "video"):
                return "Error: before is the name of another video, or end, and only videos can be put there."
            out["before"] = to
            return None
        out["start_seconds"] = time("start_seconds")
        return None if out["start_seconds"] is not None else "Error: move needs start_seconds (0 or more) or before."
    if action == "trim":
        if len(out["items"]) != 1:
            return "Error: trim one item per call (several go in one change_many call)."
        now = a.timeline[items[0]]
        given = {k: time(k) for k in ("start_seconds", "end_seconds", "seconds") if args.get(k) is not None}
        if not given or None in given.values() or ("seconds" in given and "end_seconds" in given):
            return "Error: trim needs start_seconds, end_seconds, or seconds (the new length instead of the end)."
        start = given.get("start_seconds", now["start"])
        end = start + given["seconds"] if "seconds" in given else given.get("end_seconds", now["end"])
        if end - start < 0.05:
            return f"Error: nothing would be left. {items[0]} plays from {now['start']:.2f} to {now['end']:.2f} s."
        out.update(start_seconds=round(start, 4), end_seconds=round(end, 4))
        return None
    if action == "cut":
        out["at_seconds"] = time("at_seconds")
        outside = [x for x in out["items"] if out["at_seconds"] is None or not a.timeline[x]["start"] < out["at_seconds"] < a.timeline[x]["end"]]
        return "Error: at_seconds must be inside the item, in seconds on the timeline: " + "; ".join(f"{x} plays from {a.timeline[x]['start']:.2f} to {a.timeline[x]['end']:.2f} s" for x in outside) + "." if outside else None
    if action == "volume":
        if not only("video", "sound"):
            return "Error: an overlay has no sound."
        top = 1 if "video" in kinds else 2
        out["value"] = number(args.get("value"), 0, top)
        return None if out["value"] is not None else f"Error: value is the volume from 0 (silent) to {top}; 1 is as recorded."
    if action in ("effect", "transition"):
        library = a.effects if action == "effect" else a.transitions
        pick = word(args.get(action)) or ("none" if action == "transition" and args.get("value") in (0, "0") else "")
        if action == "transition" and pick in ("none", "off", "cut"):
            out["transition"] = "none"
            return None
        if not library:
            return f"Error: the list of {action}s could not be loaded. Tell the user."
        offered = [k for k in library if only("video") or k in ("fade_in", "fade_out")]
        if "text" in kinds or "picture" in kinds or pick not in offered:
            return "Error: an overlay takes no effects." if kinds & {"text", "picture"} else f"Error: {action} is one of {', '.join(offered)}."
        spec = library[pick].get("param")
        out[action], raw = pick, args.get("value")
        if raw is None:
            raw = spec["default"] if spec else 1
        out["value"] = number(raw, 0, spec["max"] if spec else 1)
        if out["value"] is None or (action == "transition" and out["value"] < 1):
            return f"Error: value goes from {spec['min'] if spec else 0} to {spec['max'] if spec else 1}" + (f" ({spec['label']})." if spec else " (1 on, 0 off).")
        return None
    if action == "change_overlay":
        if not only("text", "picture"):
            return "Error: change_overlay is for texts and pictures laid over the video (O1, O2 and so on)."
        look, err = look_of(args, only("text"))
        out.update(look)
        return err or (None if look else "Error: give what to change: text, x, y, font_size, color or opacity.")
    return None


def _add(a, args, out):
    if args.get("media") in (None, "", []):
        if args.get("text") is None:
            return "Error: give media (a file id from find_media) or text."
        kind = "text"
    else:
        found, err = files(a, args["media"])
        if err or len(found) != 1:
            return err or "Error: add one file per call."
        kind = KIND[found[0]["kind"]] if found[0].get("kind") in KIND else ""
        out.update(media=found[0]["id"], name=str(found[0].get("name") or found[0]["id"]))
    out["kind"] = kind
    if args.get("before") not in (None, ""):
        to = "end" if word(args["before"]) == "end" else _item(a, args["before"])
        if kind != "video" or to is None or (to != "end" and a.timeline[to]["kind"] != "video"):
            return "Error: before is the name of a video on the timeline, and only a video can be put there."
        if to != "end":
            out["before"] = to
    elif args.get("at_seconds") is not None:
        out["at_seconds"] = number(args["at_seconds"], 0, 36000)
        if out["at_seconds"] is None:
            return "Error: at_seconds is 0 or more."
    elif kind != "video" and number(a.playhead, 0, 36000) is not None:
        out["at_seconds"] = round(float(a.playhead), 3)
    if kind in ("text", "picture"):
        if args.get("seconds") is not None:
            out["seconds"] = number(args["seconds"], 0.1, 36000)
            if out["seconds"] is None:
                return "Error: seconds is at least 0.1."
        look, err = look_of(args, kind == "text")
        out.update(look)
        return err
    return None


def _project(a, args, out):
    for key in ("width", "height"):
        if args.get(key) is None:
            continue
        spec = a.size.get(key)
        if not spec:
            return f"Error: the pipeline in use takes no {key} from the project. Tell the user."
        out[key] = number(args[key], spec["min"], spec["max"])
        if out[key] is None:
            return f"Error: {key} goes from {spec['min']} to {spec['max']}."
    for key, lo, hi in (("frame_rate", 1, 1000), ("clip_seconds", 0.01, 600)):
        if args.get(key) is not None:
            out[key] = whole(args[key], lo, hi) if key == "frame_rate" else number(args[key], lo, hi)
            if out[key] is None:
                return f"Error: {key} is a {'whole ' if key == 'frame_rate' else ''}number from {lo} to {hi}."
    return None if out else "Error: give width, height, frame_rate or clip_seconds."


CHECKS = {"arrange_scenes": _arrange, "set_scene_media": _scene_media, "edit_timeline": _items, "add_to_timeline": _add, "set_project": _project}


def check(a, name, args):
    """-> (an error text or None, the call in its clean form)."""
    out = {}
    err = CHECKS[name](a, args, out)
    return err, {**out, "reason": str(args.get("reason") or "").strip()}


def many(word_, n) -> str:
    return f"{word_}{'' if len(n) == 1 else 's'} {', '.join(map(str, n))}"


def seconds(v) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") + " s"


def describe(name, args) -> str:
    """One plain line for the Allow card."""
    if name == "arrange_scenes":
        which = many("scene", args["scenes"])
        where = "" if args.get("after") is None else " to the start" if args["after"] == 0 else f" after scene {args['after']}"
        return {"remove": f"Remove {which}", "duplicate": f"Duplicate {which}" + (f", put{where}" if where else ""), "leave_out": f"Leave {which} out of Generate", "include": f"Include {which} in Generate again", "move": f"Move {which}{where}"}[args["action"]]
    if name == "set_scene_media":
        where = f"{many('Scene', args['scenes'])}" if args.get("scenes") else "Every scene"
        what = "pictures and references" if args["use"] == "everything" else USES[args["use"]]
        if args.get("from_scene"):
            return f"{where}: {'add' if args['how'] == 'add' else 'use'} the {what} of scene {args['from_scene']}"
        extra = (f" at {seconds(args['at_seconds'])}" if "at_seconds" in args else "") + (f", strength {args['strength']}" if "strength" in args else "")
        verb = {"set": f"set the {what} to", "add": f"add to the {what}:", "remove": f"remove from the {what}:"}[args["how"]]
        return f"{where}: {verb} {', '.join(args['names'])}{extra}" if args["names"] else f"{where}: remove the {what}"
    if name == "edit_timeline":
        act, which = args["action"], ", ".join(args["items"])
        if act == "move":
            return f"Move {which} " + (f"to {seconds(args['start_seconds'])}" if "before" not in args else "to the end" if args["before"] == "end" else f"right before {args['before']}")
        if act == "change_overlay":
            return f"Change {which}: " + ", ".join(f"{k.replace('_', ' ')} {args[k]}" for k in ("text", *LOOK, "color") if k in args)
        return {"trim": lambda: f"Trim {which}: play from {seconds(args['start_seconds'])} to {seconds(args['end_seconds'])}", "cut": lambda: f"Cut {which} in two at {seconds(args['at_seconds'])}",
                "remove": lambda: f"Remove {which} from the timeline", "leave_out": lambda: f"Leave {which} out of the render", "include": lambda: f"Include {which} in the render again",
                "volume": lambda: f"Set the volume of {which} to {args['value']}", "effect": lambda: f"Effect on {which}: {args['effect'].replace('_', ' ')} " + (str(args["value"]) if args["value"] else "off"),
                "transition": lambda: f"Remove the transition after {which}" if args["transition"] == "none" else f"Transition after {which}: {args['transition']}, {args['value']} frames"}[act]()
    if name == "add_to_timeline":
        what = f"the text \"{args['text']}\"" if args["kind"] == "text" else f"the {args['kind']} {args['name']}"
        where = f" right before {args['before']}" if args.get("before") else f" at {seconds(args['at_seconds'])}" if "at_seconds" in args else " at the end of Video 1" if args["kind"] == "video" else " at the playhead"
        return f"Add {what}{where}" + (f" for {seconds(args['seconds'])}" if "seconds" in args else "")
    named = {"width": "width {}", "height": "height {}", "frame_rate": "{} frames per second", "clip_seconds": "default scene length {} seconds"}
    return "Set the project to: " + ", ".join(t.format(args[k]) for k, t in named.items() if k in args)
