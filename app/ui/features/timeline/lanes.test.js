import test from "node:test";
import assert from "node:assert/strict";
import { RULE, sceneLane, videoLane } from "./lanes.js";

const clip = (id, start_sec, dur_sec, more = {}) => ({ id, scene_id: null, start_sec, dur_sec, in_sec: 0, file_sec: dur_sec, media: { filename: `${id}.mp4`, subfolder: "", type: "output" }, effects: {}, ...more });

test("the Scenes row has every scene end to end, can only be picked, and says what a new video does", () => {
  const p = { num_frames_per_scene: 100, frame_rate: 25, scenes: [{ id: "a", text: "one\ntwo" }, { id: "b", text: "", excluded: true }], video_clips: [], scene_renders: { a: {} } };
  const lane = sceneLane(p, ["b"], "b"), [a, b] = lane.clips;
  assert.deepEqual([lane.label, lane.note, a.start, a.dur, b.start, b.dur], ["Scenes", RULE, 0, 4, 4, 4]);
  assert.deepEqual([a.title, b.title, a.selected, b.selected, b.excluded], ["one", "(empty scene)", false, true, true]);
  assert.deepEqual([lane.move, lane.slip, lane.insertAt, a.trim], [undefined, undefined, undefined, undefined], "nothing that cuts or moves");
  assert.deepEqual([a.head[1].title, b.head[1].title, a.head[2].text], ["Generated", "Not generated yet", "≈4.0s"]);
  assert.deepEqual(videoLane(p, [], null).clips, [], "Video 1 is empty until something is made");
});

test("Video 1 has each video at its own place, with the scene that made it", () => {
  const p = { frame_rate: 25, scenes: [{ id: "s", text: "a fox" }], scene_renders: {}, scene_variants: { s: [{ media: { filename: "x.mp4", subfolder: "", type: "output" }, text: "a red fox", rating: "9" }], gone: [{ media: { filename: "y.mp4" }, text: "rain" }] },
    video_clips: [clip("y", 5, 1, { scene_id: "gone" }), clip("x", 1, 2, { scene_id: "s" })] };
  const [x, y] = videoLane(p, ["x"], "x").clips;
  assert.deepEqual([x.id, x.start, x.dur, x.title, x.head[0].text, x.rating, x.selected], ["x", 1, 2, "a red fox", "Scene 1", "liked", true]);
  assert.deepEqual([y.id, y.start, y.title, y.head[0].text, y.head[0].title], ["y", 5, "rain", "▶ video", "The scene that made it was removed"]);
});

test("a rated clip says so: liked or disliked, whichever word the rating is saved in", async () => {
  const { mood } = await import("./lanes.js");
  assert.deepEqual(["10", "3", "Disliked: bad image", "7|loved", "", "-Just forget it-", "weird", "Perfect", "Awful", "Wrong appearance"].map(mood), ["liked", "disliked", "disliked", "liked", "", "", "", "liked", "disliked", ""]);
});

test("a picture render shows as its picture on the clip", () => {
  const p = { num_frames_per_scene: 1, frame_rate: 1,
    video_clips: [clip("a", 0, 1, { media: { filename: "FunUI_00001_.png", subfolder: "s", type: "output" } }), clip("b", 1, 1)] };
  const [a, b] = videoLane(p, [], "").clips;
  const u = new URL(a.thumbs[0], "http://x");
  assert.equal(u.pathname, "/fun/api/m/render/poster");
  assert.deepEqual(Object.fromEntries(u.searchParams), { filename: "FunUI_00001_.png", subfolder: "s", type: "output" });
  assert.equal(b.thumbs, undefined);
});

test("a picture render's still names the run that made it, so a reused file name does not show the deleted picture", () => {
  const media = { filename: "FunUI_00001_.png", subfolder: "", type: "output" };
  const thumb = (promptId) => videoLane({ frame_rate: 1, video_clips: [clip("a", 0, 1, { media, promptId })] }, [], "").clips[0].thumbs[0];
  assert.notEqual(thumb("run-1"), thumb("run-2"));
  assert.equal(new URL(thumb("run-2"), "http://x").searchParams.get("v"), "run-2");
});

test("a video clip is named by its file and shows a still of it; its signs say what they mean", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "m9", name: "beach.mp4", kind: "video" }]);
  const [a, b] = videoLane({ frame_rate: 25, video_clips: [clip("a", 0, 1, { media: null, media_ref: "m9" }), clip("b", 1, 1, { media: null, media_ref: "gone" })] }, [], "").clips;
  assert.deepEqual([a.title, b.title], ["beach.mp4", "(file deleted from the bin)"]);
  assert.deepEqual(a.thumbs, ["/fun/api/media/m9/thumb"]);
  assert.match(a.head[0].title, /from the media bin/);
});

test("a scene says which picture it starts with, ends on and takes its shape from, and shows the first frame", () => {
  const p = { num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a", text: "x", first_frame: "f1", last_frame: "l1", source_image: "s1" }, { id: "b", text: "y", source_image: "s1" }] };
  const [a, b] = sceneLane(p, [], "a").clips, titles = (x) => x.head.map((h) => h.title || "").join("|");
  assert.match(titles(a), /First frame.*Last frame.*Aspect ratio source/);
  assert.deepEqual([a.thumbs, b.thumbs], [["/fun/api/media/f1/thumb"], ["/fun/api/media/s1/thumb"]]);
  assert.doesNotMatch(titles(b), /First frame/);
});
