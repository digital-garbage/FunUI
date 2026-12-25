import test from "node:test";
import assert from "node:assert/strict";
import { videoLane } from "./lanes.js";

test("scenes and a pause become clips laid end to end", () => {
  const p = { num_frames_per_scene: 97, frame_rate: 25,
    scenes: [{ id: "a", text: "one\ntwo", gap_after_sec: 1 }, { id: "b", text: "" }] };
  const lane = videoLane(p, ["b"], "b");
  assert.deepEqual(lane.clips.map((c) => c.id), ["a", "gap:a", "b"]);
  assert.equal(lane.clips[0].title, "one");
  assert.equal(lane.clips[2].selected, true);
  assert.equal(lane.clips[2].start, lane.clips[1].start + 1);
});

test("a rated clip says so: liked or disliked, whichever word the rating is saved in", async () => {
  const { mood } = await import("./lanes.js");
  assert.deepEqual(["10", "3", "Disliked: bad image", "7|loved", "", "-Just forget it-", "weird", "Perfect", "Awful", "Wrong appearance"].map(mood), ["liked", "disliked", "disliked", "liked", "", "", "", "liked", "disliked", ""]);
});

test("a picture render shows as its picture on the clip; a video render keeps the picture the scene starts from", () => {
  const p = { num_frames_per_scene: 1, frame_rate: 1,
    scenes: [{ id: "a", text: "x", source_image: "m1" }, { id: "b", text: "y", source_image: "m2" }],
    scene_renders: { a: { media: { filename: "FunUI_00001_.png", subfolder: "s", type: "output" } }, b: { media: { filename: "b.mp4", subfolder: "", type: "output" } } } };
  const [a, b] = videoLane(p, [], "").clips;
  const u = new URL(a.thumbs[0], "http://x");
  assert.equal(u.pathname, "/fun/api/m/render/poster");
  assert.deepEqual(Object.fromEntries(u.searchParams), { filename: "FunUI_00001_.png", subfolder: "s", type: "output" });
  assert.deepEqual(b.thumbs, ["/fun/api/media/m2/thumb"]);
});

test("a picture render's still names the run that made it, so a reused file name does not show the deleted picture", () => {
  const media = { filename: "FunUI_00001_.png", subfolder: "", type: "output" };
  const thumb = (promptId) => videoLane({ num_frames_per_scene: 1, frame_rate: 1, scenes: [{ id: "a", text: "x" }], scene_renders: { a: { media, promptId } } }, [], "").clips[0].thumbs[0];
  assert.notEqual(thumb("run-1"), thumb("run-2"));
  assert.equal(new URL(thumb("run-2"), "http://x").searchParams.get("v"), "run-2");
});

test("a video clip is named by its file and shows a still of it; its signs say what they mean", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "m9", name: "beach.mp4", kind: "video" }]);
  const [a, b] = videoLane({ num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a", text: "", source: { type: "video", media_ref: "m9" } }, { id: "b", text: "", source: { type: "video", media_ref: "gone" } }] }, [], "").clips;
  assert.deepEqual([a.title, b.title], ["beach.mp4", "(file deleted from the bin)"]);
  assert.deepEqual(a.thumbs, ["/fun/api/media/m9/thumb"]);
  assert.match(a.head[0].title, /plays as it is/);
});

test("split target follows the playhead and excludes gaps and clip edges", async () => {
  const { clipAtPlayhead } = await import("./index.js");
  const p = { num_frames_per_scene: 100, frame_rate: 25, scenes: [{ id: "a", gap_after_sec: 1 }, { id: "b" }] };
  assert.equal(clipAtPlayhead(p, 1).id, "a");
  assert.equal(clipAtPlayhead(p, 6).id, "b");
  assert.equal(clipAtPlayhead(p, 4.5), undefined);
  assert.equal(clipAtPlayhead(p, 0), undefined);
});

test("a cut without words of its own is named by the scene it was cut from", () => {
  const p = { num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a", gen_unit_id: "a", text: "a fox runs" }, { id: "a2", gen_unit_id: "a", cut_offset_frames: 40, text: "" }, { id: "b", text: "" }] };
  assert.deepEqual(videoLane(p, [], "").clips.map((x) => x.title), ["a fox runs", "a fox runs", "(empty scene)"]);
});

test("a clip says which picture it starts with, ends on and takes its shape from, and shows the first frame", () => {
  const p = { num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a", text: "x", first_frame: "f1", last_frame: "l1", source_image: "s1" }, { id: "b", text: "y", source_image: "s1" }] };
  const [a, b] = videoLane(p, [], "a").clips, titles = (x) => x.head.map((h) => h.title || "").join("|");
  assert.match(titles(a), /First frame.*Last frame.*Aspect ratio source/);
  assert.deepEqual([a.thumbs, b.thumbs], [["/fun/api/media/f1/thumb"], ["/fun/api/media/s1/thumb"]]);
  assert.doesNotMatch(titles(b), /First frame/);
});
