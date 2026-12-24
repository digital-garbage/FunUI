import test from "node:test";
import assert from "node:assert/strict";
import { timecode, sourceOf, segmentAt, isPicture } from "./index.js";

test("timecode is hours:minutes:seconds:frames at the project rate", () => {
  assert.equal(timecode(0, 25), "00:00:00:00");
  assert.equal(timecode(3725.5, 25), "01:02:05:12");
});

test("a clip's picture: a generated clip comes from its whole render, a reversed one cut and turned by the server, a bin clip by its ref, nothing when not made yet", () => {
  const open = { id: "p 1", scene_renders: { a: { media: { filename: "a.mp4", subfolder: "", type: "output" }, inSec: 1 } } };
  const got = sourceOf({ id: "a", source_in: 0.5, effects: { reverse: true } }, open, 3);
  assert.equal(got.from, 0);
  const u = new URL(got.url, "http://x");
  assert.equal(u.pathname, "/fun/api/m/render/projects/p%201/preview-segment/a");
  assert.deepEqual(Object.fromEntries(u.searchParams), { filename: "a.mp4", subfolder: "", type: "output", render_in: "1", src_in: "0.5", dur: "3" });
  const whole = sourceOf({ id: "a", source_in: 0.5 }, open, 3), w = new URL(whole.url, "http://x");
  assert.equal(w.pathname, "/fun/api/m/render/result");
  assert.deepEqual(Object.fromEntries(w.searchParams), { filename: "a.mp4", subfolder: "", type: "output", play: "1" });
  assert.equal(whole.from, 1.5);
  assert.equal(sourceOf({ id: "a", source_in: 2 }, open, 1).url, whole.url, "a trim or a split asks for no new file");
  assert.deepEqual(sourceOf({ id: "v", source: { type: "video", media_ref: "m 1" }, source_in: 2 }, open, 3), { url: "/fun/api/media/m%201/file", from: 2 });
  const back = new URL(sourceOf({ id: "v", source: { type: "video", media_ref: "m1" }, source_in: 2, effects: { reverse: true } }, open, 3).url, "http://x");
  assert.deepEqual(Object.fromEntries(back.searchParams), { bin: "m1", src_in: "2", dur: "3" });
  assert.equal(sourceOf({ id: "b" }, open, 3), null);
  assert.equal(sourceOf({ id: "v", source: { type: "video" } }, open, 3), null);
});

test("at the very end of the cut the last clip stays on screen instead of the empty monitor", () => {
  const open = { id: "p", frame_rate: 25, num_frames_per_scene: 50, scenes: [{ id: "a", text: "x" }, { id: "b", text: "y" }] };   // 2 s each
  assert.equal(segmentAt(open, 0).id, "a");
  assert.equal(segmentAt(open, 2).id, "b", "a boundary belongs to the clip that starts there");
  assert.equal(segmentAt(open, 4).id, "b", "playback stopped at the end: the last frame stays");
  assert.equal(segmentAt(open, 5), null);
});

test("a render that is a picture file is shown as the picture itself, straight from the server, not as a cut clip", () => {
  const open = { id: "p", scene_renders: { a: { media: { filename: "FunUI_00001_.png", subfolder: "x", type: "output" } }, b: { media: { filename: "b.mp4", subfolder: "", type: "output" } } } };
  const got = sourceOf({ id: "a" }, open, 1);
  assert.equal(got.picture, true);
  const u = new URL(got.url, "http://x");
  assert.equal(u.pathname, "/view");
  assert.deepEqual(Object.fromEntries(u.searchParams), { filename: "FunUI_00001_.png", subfolder: "x", type: "output" });
  assert.equal(sourceOf({ id: "b" }, open, 1).picture, undefined);
  assert.deepEqual(["a.PNG", "a.jpg", "a.jpeg", "a.webp", "a.mp4", "", undefined].map(isPicture), [true, true, true, true, false, false, false]);
});

test("a render's address names the run that made it, so a file name that came to mean another video is loaded again", () => {
  const media = { filename: "FunUI_00001_.mp4", subfolder: "", type: "output" };
  const before = sourceOf({ id: "a" }, { id: "p", scene_renders: { a: { media, promptId: "run-1" } } }, 2).url;
  const after = sourceOf({ id: "a" }, { id: "p", scene_renders: { a: { media, promptId: "run-2" } } }, 2).url;     // the output folder was emptied; the next run got the same name
  assert.notEqual(before, after);
  assert.equal(new URL(after, "http://x").searchParams.get("v"), "run-2");
  const picture = { filename: "FunUI_00001_.png", subfolder: "", type: "output" };
  assert.notEqual(sourceOf({ id: "a" }, { id: "p", scene_renders: { a: { media: picture, promptId: "run-1" } } }, 1).url,
    sourceOf({ id: "a" }, { id: "p", scene_renders: { a: { media: picture, promptId: "run-2" } } }, 1).url);
});
