"""Projects from before videos had a row of their own open with the same picture and sound at the same time."""

import copy

from core import projects, scene_videos

FILE = {"filename": "a.mp4", "subfolder": "", "type": "output"}
OTHER = {"filename": "b.mp4", "subfolder": "", "type": "output"}


def split(**more):
    doc = {"num_frames_per_scene": 100, "frame_rate": 25, **more}
    was = copy.deepcopy(doc)
    out = scene_videos.split(doc)
    assert doc == was, "the file's own data is not touched"
    return out


def row(doc):
    return [(c["id"], c["scene_id"], round(c["start_sec"], 3), round(c["dur_sec"], 3), round(c["in_sec"], 3)) for c in doc["video_clips"]]


def test_each_clip_becomes_a_video_where_it_stood_and_a_scene_without_one_leaves_its_place_free():
    got = split(scenes=[{"id": "a", "gap_after_sec": 1}, {"id": "b"}, {"id": "c", "audio_volume": 0.4, "effects": {"blur": 1}, "excluded": True}],
                scene_renders={"a": {"media": FILE, "promptId": "p", "durationSec": 4.5}, "c": {"media": OTHER}})
    assert row(got) == [("v_a", "a", 0, 4.5, 0), ("v_c", "c", 9.5, 4, 0)]
    assert [s["id"] for s in got["scenes"]] == ["a", "b", "c"] and not any(k in s for s in got["scenes"] for k in scene_videos.CLIP_FIELDS)
    a, c = got["video_clips"]
    assert (a["promptId"], a["file_sec"], c["audio_volume"], c["effects"], c["excluded"], got["scenes"][2]["excluded"]) == ("p", 4.5, 0.4, {"blur": 1}, True, True)
    assert scene_videos.split(got) is got, "once is enough"


def test_the_cuts_of_one_clip_are_one_scene_again_and_two_videos_of_its_file():
    got = split(scenes=[{"id": "a", "text": "x", "frames": 41, "frames_mode": "timeline", "fps": 25, "fps_mode": "timeline"}, {"id": "a2", "gen_unit_id": "a", "cut_offset_frames": 40, "frames": 60, "frames_mode": "timeline"}],
                scene_renders={"a": {"media": FILE, "inSec": 0}, "a2": {"media": FILE, "inSec": 1.6}},
                scene_variants={"a": [{"media": FILE, "secs": 4}]})
    [scene] = got["scenes"]
    assert (scene["id"], scene["text"], scene["frames_mode"], scene["fps_mode"]) == ("a", "x", "project", "custom"), "together they have the project's length again"
    assert row(got) == [("v_a", "a", 0, 1.64, 0), ("v_a2", "a", 1.64, 2.4, 1.6)]
    assert [c["file_sec"] for c in got["video_clips"]] == [4, 4] and got["scene_renders"] == {"a": {"media": FILE, "durationSec": 4, "frames": 100}}


def test_an_order_made_by_hand_becomes_the_scenes_order():
    got = split(scenes=[{"id": "a"}, {"id": "b"}, {"id": "c"}], timeline_manually_ordered=True, timeline_order=["c", "gone", "a"], scene_renders={"a": {"media": FILE}, "c": {"media": OTHER}})
    assert [s["id"] for s in got["scenes"]] == ["c", "a", "b"] and row(got) == [("v_c", "c", 0, 4, 0), ("v_a", "a", 4, 4, 0)]
    assert "timeline_order" not in got


def test_a_video_from_the_bin_and_a_reused_copy_are_no_scenes():
    got = split(scenes=[{"id": "v", "source": {"type": "video", "media_ref": "m1"}, "source_dur": 3, "source_in": 1}, {"id": "r", "reused": True, "source_dur": 2}, {"id": "a"}],
                scene_renders={"r": {"media": FILE}}, export_size_from="v")
    assert [s["id"] for s in got["scenes"]] == ["a"]
    assert row(got)[0] == ("v_v", None, 0, 3, 1) and got["video_clips"][0]["media_ref"] == "m1" and got["video_clips"][1]["scene_id"] is None
    assert got["export_size_from"] == "v_v" and split(scenes=[{"id": "a"}], export_size_from="a")["export_size_from"] == ""


def test_a_sound_that_rode_on_its_clip_stands_where_it_was_heard():
    got = split(scenes=[{"id": "a"}, {"id": "b", "audio_separated": True, "source_in": 0.5}], scene_renders={"a": {"media": OTHER}, "b": {"media": FILE, "inSec": 1}},
                audio_tracks=[{"id": "t", "kind": "separated", "scene_id": "b", "offset_sec": 0.25}, {"id": "m", "kind": "overlay", "media_ref": "x"}])
    t, music = got["audio_tracks"]
    assert (t["kind"], t["start_sec"], t["source_in_sec"], t["source_dur"], t["pinned_media"], "scene_id" in t) == ("detached", 4.25, 1.5, 4, FILE, False)
    assert music == {"id": "m", "kind": "overlay", "media_ref": "x"} and got["video_clips"][1]["audio_volume"] == 0


def test_broken_values_cost_themselves_and_not_the_project():
    broken = {"scenes": [{"id": "a", "text": "x", "frames": "many", "frames_mode": "timeline", "gap_after_sec": float("nan"), "gen_unit_id": 7, "source": "video"}, 3, None, {"text": "no id"}, {"id": ["x"], "text": "odd"}],
              "scene_renders": {"a": {"media": {"filename": "a.mp4"}, "durationSec": "long", "inSec": True}, "z": 4}, "scene_variants": [], "audio_tracks": [{"kind": "separated", "scene_id": ["a"]}, 9],
              "timeline_order": [None, {}], "timeline_manually_ordered": True, "num_frames_per_scene": "x", "frame_rate": None}
    got = projects.Project.from_dict(broken)
    assert [s.text for s in got.scenes] == ["x", "no id", "odd"] and len(got.video_clips) == 1 and got.video_clips[0]["dur_sec"] > 0
    for odd in ({"scenes": None}, {"scenes": {}}, {}, {"scenes": [], "scene_renders": 5}):
        assert projects.Project.from_dict(odd).video_clips == []


def test_a_project_carried_over_and_saved_reads_the_same():
    doc = {"scenes": [{"id": "a", "frames": 50, "frames_mode": "timeline"}, {"id": "b"}], "scene_renders": {"a": {"media": FILE, "durationSec": 2}}}
    once = projects.Project.from_dict(doc)
    again = projects.Project.from_dict(once.to_dict())
    assert (again.video_clips, again.scene_renders, [s.frames for s in again.scenes]) == (once.video_clips, once.scene_renders, [50, None])
    assert projects.lost(doc, once) == [], "nothing is said to be missing"
