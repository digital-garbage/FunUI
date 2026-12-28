import test from "node:test";
import assert from "node:assert/strict";
import { timecode, sourceOf, segmentAt, isPicture } from "./index.js";

test("timecode is hours:minutes:seconds:frames at the project rate", () => {
  assert.equal(timecode(0, 25), "00:00:00:00");
  assert.equal(timecode(3725.5, 25), "01:02:05:12");
});

test("a clip's picture: a generated clip comes from its whole render, a reversed one cut and turned by the server, a bin clip by its ref, nothing without a file", () => {
  const open = { id: "p 1" }, media = { filename: "a.mp4", subfolder: "", type: "output" };
  const got = sourceOf({ id: "v", media, in_sec: 1.5, dur_sec: 3, effects: { reverse: true } }, open);
  assert.equal(got.from, 0);
  const u = new URL(got.url, "http://x");
  assert.equal(u.pathname, "/fun/api/m/render/projects/p%201/preview-segment/v");
  assert.deepEqual(Object.fromEntries(u.searchParams), { filename: "a.mp4", subfolder: "", type: "output", src_in: "1.5", dur: "3" });
  const whole = sourceOf({ id: "v", media, in_sec: 1.5, dur_sec: 3 }, open), w = new URL(whole.url, "http://x");
  assert.equal(w.pathname, "/fun/api/m/render/result");
  assert.deepEqual(Object.fromEntries(w.searchParams), { filename: "a.mp4", subfolder: "", type: "output", play: "1" });
  assert.equal(whole.from, 1.5);
  assert.equal(sourceOf({ id: "v2", media, in_sec: 2, dur_sec: 1 }, open).url, whole.url, "a trim or a split asks for no new file");
  assert.deepEqual(sourceOf({ id: "b", media_ref: "m 1", in_sec: 2, dur_sec: 3 }, open), { url: "/fun/api/media/m%201/file", from: 2 });
  const back = new URL(sourceOf({ id: "b", media_ref: "m1", in_sec: 2, dur_sec: 3, effects: { reverse: true } }, open).url, "http://x");
  assert.deepEqual(Object.fromEntries(back.searchParams), { bin: "m1", src_in: "2", dur: "3" });
  assert.equal(sourceOf({ id: "b", media: null, media_ref: null }, open), null);
});

test("at the very end of the cut the last clip stays on screen instead of the empty monitor", () => {
  const open = { id: "p", video_clips: [{ id: "a", start_sec: 0, dur_sec: 2 }, { id: "b", start_sec: 2, dur_sec: 2 }] };
  assert.equal(segmentAt(open, 0).id, "a");
  assert.equal(segmentAt(open, 2).id, "b", "a boundary belongs to the clip that starts there");
  assert.equal(segmentAt(open, 4).id, "b", "playback stopped at the end: the last frame stays");
  assert.equal(segmentAt(open, 5), null);
});

test("a render that is a picture file is shown as the picture itself, straight from the server, not as a cut clip", () => {
  const open = { id: "p" };
  const got = sourceOf({ id: "a", media: { filename: "FunUI_00001_.png", subfolder: "x", type: "output" } }, open);
  assert.equal(got.picture, true);
  const u = new URL(got.url, "http://x");
  assert.equal(u.pathname, "/view");
  assert.deepEqual(Object.fromEntries(u.searchParams), { filename: "FunUI_00001_.png", subfolder: "x", type: "output" });
  assert.equal(sourceOf({ id: "b", media: { filename: "b.mp4", subfolder: "", type: "output" } }, open).picture, undefined);
  assert.deepEqual(["a.PNG", "a.jpg", "a.jpeg", "a.webp", "a.mp4", "", undefined].map(isPicture), [true, true, true, true, false, false, false]);
});

test("a render's address names the run that made it, so a file name that came to mean another video is loaded again", () => {
  const media = { filename: "FunUI_00001_.mp4", subfolder: "", type: "output" };
  const before = sourceOf({ id: "a", media, promptId: "run-1" }, { id: "p" }).url;
  const after = sourceOf({ id: "a", media, promptId: "run-2" }, { id: "p" }).url;     // the output folder was emptied; the next run got the same name
  assert.notEqual(before, after);
  assert.equal(new URL(after, "http://x").searchParams.get("v"), "run-2");
  const picture = { filename: "FunUI_00001_.png", subfolder: "", type: "output" };
  assert.notEqual(sourceOf({ id: "a", media: picture, promptId: "run-1" }, { id: "p" }).url,
    sourceOf({ id: "a", media: picture, promptId: "run-2" }, { id: "p" }).url);
});
