import threading

import pytest

from engine.modules.prompt_enhancer import helper, helper_edits, rules
from modules.output.render import library

MEDIA = [{"id": "p1", "name": "beach.png", "kind": "image", "tags": ["Sea"], "width": 1024, "height": 576}, {"id": "p2", "name": "wood.png", "kind": "image", "tags": []},
         {"id": "v1", "name": "drone.mp4", "kind": "video", "tags": ["sea"]}, {"id": "s1", "name": "rain.mp3", "kind": "audio", "tags": []}]
TIMELINE = [{"id": "V1", "kind": "video", "start": 0, "end": 4}, {"id": "V2", "kind": "video", "start": 4, "end": 8}, {"id": "A1", "kind": "sound", "start": 0, "end": 10}, {"id": "O1", "kind": "text", "start": 1, "end": 3},
            {"id": "O2", "kind": "picture", "start": 1, "end": 3}]
SIZE = {"width": {"input": "width", "min": 256, "max": 2048, "step": 32}, "height": {"input": "height", "min": 256, "max": 2048, "step": 32}}


def acts(told=None, **over):
    seen = []

    def on_event(ev):
        if ev["kind"] == "action_request":
            seen.append(ev)
            threading.Timer(0.01, lambda: rules.decide(ev["id"], True, **(told or {}))).start()
    a = helper.Actions(3, on_event, wait=2, **{"media": MEDIA, "timeline": TIMELINE, "size": SIZE, "library": library.payload(), **over})
    a.seen = seen
    return a


def test_tools_stay_few_and_every_one_belongs_to_a_kind():
    names = [t["function"]["name"] for t in helper.tools(True)]
    assert len(names) == len(set(names)) <= 25
    assert set(helper_edits.NAMES) <= set(names) and not set(helper.GONE) & set(names)
    grouped = {n for g in helper.GROUPS.values() for n in g}
    assert grouped <= set(names) and set(helper_edits.NAMES) <= grouped


@pytest.mark.parametrize("asked, tool", [("mute the second video", "edit_timeline"), ("put scene 3 first", "arrange_scenes"), ("delete scene 2", "arrange_scenes"), ("use the beach picture as the first frame", "set_scene_media"),
                                         ("add a title that says Hello", "add_to_timeline"), ("make it 1280x720", "set_project"), ("add the rain sound", "add_to_timeline"), ("trim V2 to three seconds", "edit_timeline")])
def test_a_request_brings_the_tool_it_needs(asked, tool):
    assert tool in [t["function"]["name"] for t in helper.tools(False, helper.intent(asked))]
    assert helper.wants_change(asked)


@pytest.mark.parametrize("name, args, clean, card", [
    ("arrange_scenes", {"action": "Delete", "scenes": "2"}, {"action": "remove", "scenes": [2]}, "Remove scene 2"),
    ("arrange_scenes", {"action": "move", "scenes": [3], "after": 0}, {"action": "move", "scenes": [3], "after": 0}, "Move scene 3 to the start"),
    ("arrange_scenes", {"action": "duplicate", "scenes": [1, 1]}, {"action": "duplicate", "scenes": [1]}, "Duplicate scene 1"),
    ("set_scene_media", {"use": "first_frame", "media": ["p1"], "scenes": [2]}, {"use": "first_frame", "how": "set", "scenes": [2], "media": ["p1"], "names": ["beach.png"]}, "Scene 2: set the first frame to beach.png"),
    ("set_scene_media", {"use": "references", "how": "remove"}, {"use": "reference", "how": "remove", "media": [], "names": []}, "Every scene: remove the references"),
    ("set_scene_media", {"use": "everything", "from_scene": 1, "scenes": [2, 3]}, {"use": "everything", "how": "set", "from_scene": 1, "scenes": [2, 3]}, "Scenes 2, 3: use the pictures and references of scene 1"),
    ("set_scene_media", {"use": "guide_frame", "how": "add", "media": "p2", "scenes": [1], "at_seconds": "1.5", "strength": 0.5}, {"use": "guide_frame", "how": "add", "scenes": [1], "media": ["p2"], "names": ["wood.png"], "at_seconds": 1.5, "strength": 0.5},
     "Scene 1: add to the guide frames: wood.png at 1.5 s, strength 0.5"),
    ("edit_timeline", {"action": "move", "items": ["v2"], "before": "v1"}, {"action": "move", "items": ["V2"], "before": "V1"}, "Move V2 right before V1"),
    ("edit_timeline", {"action": "trim", "items": ["V1"], "seconds": 3}, {"action": "trim", "items": ["V1"], "start_seconds": 0, "end_seconds": 3}, "Trim V1: play from 0 s to 3 s"),
    ("edit_timeline", {"action": "cut", "items": ["V2", "A1"], "at_seconds": 6}, {"action": "cut", "items": ["V2", "A1"], "at_seconds": 6}, "Cut V2, A1 in two at 6 s"),
    ("edit_timeline", {"action": "effect", "items": ["V1"], "effect": "reverse"}, {"action": "effect", "items": ["V1"], "effect": "reverse", "value": 1}, "Effect on V1: reverse 1"),
    ("edit_timeline", {"action": "effect", "items": ["A1"], "effect": "fade out", "value": 2}, {"action": "effect", "items": ["A1"], "effect": "fade_out", "value": 2}, "Effect on A1: fade out 2"),
    ("edit_timeline", {"action": "transition", "items": ["V1"], "transition": "crossfade"}, {"action": "transition", "items": ["V1"], "transition": "crossfade", "value": 16}, "Transition after V1: crossfade, 16 frames"),
    ("edit_timeline", {"action": "transition", "items": ["V1"], "transition": "none"}, {"action": "transition", "items": ["V1"], "transition": "none"}, "Remove the transition after V1"),
    ("edit_timeline", {"action": "volume", "items": ["V1", "V2"], "value": 0}, {"action": "volume", "items": ["V1", "V2"], "value": 0}, "Set the volume of V1, V2 to 0"),
    ("edit_timeline", {"action": "change_overlay", "items": ["O1"], "text": " Bye ", "y": 0.9}, {"action": "change_overlay", "items": ["O1"], "text": "Bye", "y": 0.9}, "Change O1: text Bye, y 0.9"),
    ("add_to_timeline", {"text": "Hello", "seconds": 2}, {"kind": "text", "text": "Hello", "seconds": 2}, 'Add the text "Hello" at the playhead for 2 s'),
    ("add_to_timeline", {"media": "v1", "before": "V1"}, {"kind": "video", "media": "v1", "name": "drone.mp4", "before": "V1"}, "Add the video drone.mp4 right before V1"),
    ("add_to_timeline", {"media": ["s1"], "at_seconds": 0}, {"kind": "sound", "media": "s1", "name": "rain.mp3", "at_seconds": 0}, "Add the sound rain.mp3 at 0 s"),
    ("set_project", {"width": 1280, "height": "720"}, {"width": 1280, "height": 720}, "Set the project to: width 1280, height 720"),
])
def test_a_good_call_is_written_out_clean_and_shown_in_plain_words(name, args, clean, card):
    a = acts()
    out = a({"name": name, "args": {**args, "reason": "r"}})
    assert out.startswith("Allowed"), out
    assert a.seen[0]["args"] == {**clean, "reason": "r"} and a.seen[0]["summary"] == card


@pytest.mark.parametrize("name, args", [
    ("arrange_scenes", {"action": "explode", "scenes": [1]}), ("arrange_scenes", {"action": "remove", "scenes": []}), ("arrange_scenes", {"action": "remove", "scenes": [4]}), ("arrange_scenes", {"action": "remove", "scenes": [True]}),
    ("arrange_scenes", {"action": "move", "scenes": [1]}), ("arrange_scenes", {"action": "move", "scenes": [1], "after": 1}), ("arrange_scenes", {"action": "move", "scenes": [1], "after": 9}),
    ("set_scene_media", {"use": "poster", "media": ["p1"]}), ("set_scene_media", {"use": "first_frame", "media": ["nope"]}), ("set_scene_media", {"use": "first_frame", "media": ["v1"]}), ("set_scene_media", {"use": "first_frame", "media": ["p1", "p2"]}),
    ("set_scene_media", {"use": "reference"}), ("set_scene_media", {"use": "everything", "media": ["p1"]}), ("set_scene_media", {"use": "reference", "from_scene": 2, "scenes": [2]}), ("set_scene_media", {"use": "resolution_source", "media": ["s1"]}),
    ("set_scene_media", {"use": "guide_frame", "media": ["p1"], "strength": 5}), ("set_scene_media", {"use": "reference", "media": ["p1"], "scenes": [7]}),
    ("edit_timeline", {"action": "remove", "items": ["V9"]}), ("edit_timeline", {"action": "remove", "items": []}), ("edit_timeline", {"action": "move", "items": ["V1"]}), ("edit_timeline", {"action": "move", "items": ["V1"], "start_seconds": -1}),
    ("edit_timeline", {"action": "move", "items": ["A1"], "before": "V1"}), ("edit_timeline", {"action": "trim", "items": ["V1"], "start_seconds": 5}), ("edit_timeline", {"action": "trim", "items": ["V1", "V2"], "seconds": 1}),
    ("edit_timeline", {"action": "cut", "items": ["V1"], "at_seconds": 6}), ("edit_timeline", {"action": "cut", "items": ["V1"]}), ("edit_timeline", {"action": "volume", "items": ["V1"], "value": float("nan")}), ("edit_timeline", {"action": "volume", "items": ["O1"], "value": 1}),
    ("edit_timeline", {"action": "effect", "items": ["V1"], "effect": "explode"}), ("edit_timeline", {"action": "effect", "items": ["A1"], "effect": "blur"}), ("edit_timeline", {"action": "effect", "items": ["V1"], "effect": "blur", "value": 7}),
    ("edit_timeline", {"action": "transition", "items": ["A1"], "transition": "crossfade"}), ("edit_timeline", {"action": "change_overlay", "items": ["O2"], "text": "x"}), ("edit_timeline", {"action": "change_overlay", "items": ["O1"], "color": "red"}),
    ("edit_timeline", {"action": "leave_out", "items": ["A1"]}), ("add_to_timeline", {}), ("add_to_timeline", {"text": " "}), ("add_to_timeline", {"media": "s1", "before": "V1"}), ("add_to_timeline", {"media": "zz"}),
    ("set_project", {}), ("set_project", {"width": 99999}), ("set_project", {"frame_rate": 0}), ("set_project", {"frame_rate": 23.5}), ("set_project", {"clip_seconds": 0}),
])
def test_a_bad_call_never_reaches_the_person(name, args):
    a = acts()
    out = a({"name": name, "args": args})
    assert out.startswith("Error") and not a.seen, out


def test_what_the_model_or_the_pipeline_does_not_take_is_said():
    a = acts(takes=["first_frame"], size={})
    assert "takes no references" in a({"name": "set_scene_media", "args": {"use": "reference", "media": ["p1"]}})
    assert a({"name": "set_scene_media", "args": {"use": "reference", "how": "remove", "reason": "r"}}).startswith("Allowed")
    assert a({"name": "set_scene_media", "args": {"use": "resolution_source", "media": ["p1"], "reason": "r"}}).startswith("Allowed")
    assert "takes no width" in a({"name": "set_project", "args": {"width": 512}})
    assert "could not be loaded" in acts(library=None)({"name": "edit_timeline", "args": {"action": "effect", "items": ["V1"], "effect": "blur"}})


def test_find_media_searches_names_and_tags_and_pages():
    a = acts()
    found = a({"name": "find_media", "args": {"query": "sea"}})
    assert found.startswith("2 file(s) match; showing 1 to 2.") and "p1: beach.png (picture 1024x576; tags: Sea)" in found and "v1: drone.mp4 (video" in found
    assert "beach" not in a({"name": "find_media", "args": {"query": "sea", "kind": "video"}})
    assert "bin has 4" in a({"name": "find_media", "args": {"query": "zebra"}}) and not a.seen and a.changes == 0
    many = acts(media=[{"id": f"m{i}", "name": f"f{i}", "kind": "image"} for i in range(50)])
    assert "offset 40" in many({"name": "find_media", "args": {"query": ""}}) and "m49" in many({"name": "find_media", "args": {"query": "", "offset": 40}})


def test_what_is_added_without_a_time_starts_where_the_playhead_stood_when_it_was_asked():
    a = acts(playhead=2.5)
    a({"name": "add_to_timeline", "args": {"text": "Hi", "reason": "r"}})
    a({"name": "add_to_timeline", "args": {"media": "v1", "reason": "r"}})
    assert [x["summary"] for x in a.seen] == ['Add the text "Hi" at 2.5 s', "Add the video drone.mp4 at the end of Video 1"]


def test_after_a_change_the_model_works_with_the_timeline_as_it_is_now():
    a = acts(told={"told": "On the timeline now: V3", "scenes": 2, "timeline": [{"id": "V3", "kind": "video", "start": 0, "end": 2}, "junk", {"id": "V4"}]})
    assert "On the timeline now: V3" in a({"name": "edit_timeline", "args": {"action": "remove", "items": ["V1"], "reason": "r"}})
    assert set(a.timeline) == {"V3"} and a.scenes == 2
    assert a({"name": "edit_timeline", "args": {"action": "remove", "items": ["V1"]}}).startswith("Error")


def test_timeline_changes_go_into_one_batch_and_a_tool_that_is_gone_names_the_new_one():
    a = acts()
    out = a({"name": "change_many", "args": {"reason": "r", "changes": [{"tool": "edit_timeline", "args": {"action": "volume", "items": ["V1"], "value": 0}}, {"tool": "edit_timeline", "args": {"action": "trim", "items": ["V2"], "seconds": 2}}]}})
    assert out.startswith("Allowed") and len(a.seen) == 1 and "2. Trim V2" in a.seen[0]["summary"]
    assert "edit_timeline with action cut" in a({"name": "cut_video", "args": {"scene": 1}})
