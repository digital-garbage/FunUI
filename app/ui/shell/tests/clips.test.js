import test from "node:test";
import assert from "node:assert/strict";
import { clipAt, clipsOf, cutSeconds, dividerAt, endOf, insert, makeRoom, move, nextTo, occupied, overwrite, place, removeClips, roomOf, slip, split, swapPlaces, totalSeconds, trim } from "../clips.js";

const clip = (id, start_sec, dur_sec, more = {}) => ({ id, start_sec, dur_sec, in_sec: 0, file_sec: dur_sec, media: { filename: `${id}.mp4` }, effects: {}, video_transition: "", ...more });
/** Three videos of 4 s one after another. */
const row = (...more) => ({ frame_rate: 25, scenes: [], video_clips: [clip("a", 0, 4), clip("b", 4, 4), clip("c", 8, 4), ...more] });
const at = (p) => clipsOf(p).map((k) => [k.media.filename[0], k.start_sec, k.dur_sec, k.in_sec]);

test("a new video of the same length, or a longer one, takes the place of the old one; what it reaches into loses its start and nothing moves", () => {
  const p = row();
  const same = place(p, clip("n", 0, 4), 4);
  assert.deepEqual(at(p), [["a", 0, 4, 0], ["n", 4, 4, 0], ["c", 8, 4, 0]]);
  assert.deepEqual(same.replaced.map((x) => [x.clip.id, x.sec]), [["b", 4]]);
  const longer = place(p, clip("m", 0, 5.5), 4);
  assert.deepEqual(at(p), [["a", 0, 4, 0], ["m", 4, 5.5, 0], ["c", 9.5, 2.5, 1.5]]);
  assert.deepEqual(longer.replaced.map((x) => [x.clip.media.filename, x.sec]), [["n.mp4", 4], ["c.mp4", 1.5]]);
});

test("a shorter new video keeps the tail of the old one", () => {
  const p = row();
  place(p, clip("n", 0, 1.5), 4);
  assert.deepEqual(at(p), [["a", 0, 4, 0], ["n", 4, 1.5, 0], ["b", 5.5, 2.5, 1.5], ["c", 8, 4, 0]]);
});

test("a video put in the middle of another leaves both its ends, each with its own fade and only the last with its seam", () => {
  const p = { video_clips: [clip("a", 0, 10, { effects: { fade_in: 1, fade_out: 2, grade: "warm" }, video_transition: "fade", transition_frames: 8 })] };
  place(p, clip("n", 0, 2), 3);
  assert.deepEqual(at(p), [["a", 0, 3, 0], ["n", 3, 2, 0], ["a", 5, 5, 5]]);
  const [head, , tail] = clipsOf(p);
  assert.notEqual(head.id, tail.id);
  assert.deepEqual([head.effects, head.video_transition, tail.effects, tail.video_transition], [{ fade_in: 1, grade: "warm" }, "", { fade_out: 2, grade: "warm" }, "fade"]);
});

test("videos that only touch are not in each other's way, and no flash of a video is left over", () => {
  const p = row();
  assert.deepEqual([occupied(p, 12, 20), occupied(p, 11.9, 12), occupied({}, 0, 1)], [false, true, false]);
  assert.deepEqual(overwrite(p, 12, 20), []);
  overwrite(p, 4.02, 7.98);
  assert.deepEqual(clipsOf(p).map((k) => k.id), ["a", "c"], "the two hundredths of a second at each end go too");
});

test("dragging a video over another one replaces what it covers and leaves a gap where it was; it stops at zero", () => {
  const p = row();
  assert.equal(move(p, ["c"], -3), true);
  assert.deepEqual(at(p), [["a", 0, 4, 0], ["b", 4, 1, 0], ["c", 5, 4, 0]]);
  assert.equal(move(p, ["c"], -99), true);
  assert.deepEqual(at(p), [["c", 0, 4, 0], ["b", 4, 1, 0]]);
  assert.equal(move(p, ["c"], -1), false);
});

test("several videos dragged together keep their distance and do not replace each other", () => {
  const p = row();
  move(p, ["a", "b"], 2);
  assert.deepEqual(at(p), [["a", 2, 4, 0], ["b", 6, 4, 0], ["c", 10, 2, 2]]);
});

test("a video dropped on a divider goes in between; the ones it passed close up and the rest stays", () => {
  const p = row(clip("d", 13, 1));
  assert.equal(insert(p, ["c"], 4), true);
  assert.deepEqual(at(p), [["a", 0, 4, 0], ["c", 4, 4, 0], ["b", 8, 4, 0], ["d", 13, 1, 0]]);
  insert(p, ["a"], 8);
  assert.deepEqual(at(p).map((x) => x.slice(0, 2)), [["c", 0], ["a", 4], ["b", 8], ["d", 13]]);
  assert.equal(insert(p, ["b"], 0), true, "in front of the first one");
  assert.deepEqual(at(p).map((x) => x.slice(0, 2)), [["b", 0], ["c", 4], ["a", 8], ["d", 13]]);
});

test("two videos dropped on a divider keep their order", () => {
  const p = row(clip("d", 12, 4));
  insert(p, ["c", "d"], 4);
  assert.deepEqual(at(p).map((x) => x.slice(0, 2)), [["a", 0], ["c", 4], ["d", 8], ["b", 12]]);
  const q = row(clip("d", 12, 4));
  insert(q, ["a", "b"], 12);
  assert.deepEqual(at(q).map((x) => x.slice(0, 2)), [["c", 0], ["a", 4], ["b", 8], ["d", 12]]);
});

test("a divider is found near the pointer: between two videos that touch and before the first, not at a gap, a free end or the dragged video's own edges", () => {
  const p = { video_clips: [clip("a", 0, 4), clip("b", 4, 4), clip("c", 10, 4)] };
  assert.deepEqual([dividerAt(p, 4.1, 0.2), dividerAt(p, 0.1, 0.2), dividerAt(p, 4.5, 0.2), dividerAt(p, 8, 0.2), dividerAt(p, 10, 0.2), dividerAt(p, 14, 0.2)], [4, 0, null, null, null, null]);
  assert.deepEqual([dividerAt(p, 4, 0.2, ["b"]), dividerAt(p, 0, 0.2, ["a"]), dividerAt(p, 4, 0.2, ["c"]), dividerAt({}, 0, 1)], [null, null, 4, null]);
});

test("room for a video from outside is taken from the pauses first", () => {
  const p = { video_clips: [clip("a", 0, 4), clip("b", 4, 4), clip("c", 9, 4)] };
  makeRoom(p, 4, 3);
  assert.deepEqual(at(p).map((x) => x.slice(0, 2)), [["a", 0], ["b", 7], ["c", 11]]);
  const q = { video_clips: [clip("a", 0, 4), clip("b", 4, 4), clip("c", 20, 4)] };
  makeRoom(q, 4, 3);
  assert.deepEqual(at(q).map((x) => x[1]), [0, 7, 20]);
});

test("trading places keeps the two on the same stretch, whatever their lengths", () => {
  const p = { video_clips: [clip("a", 0, 2, { video_transition: "fade" }), clip("b", 3, 5)] };
  assert.equal(swapPlaces(p, "a", 1), true);
  assert.deepEqual(at(p).map((x) => x.slice(0, 3)), [["b", 0, 5], ["a", 6, 2]]);
  assert.equal(clipsOf(p)[1].video_transition, "");
  assert.deepEqual([swapPlaces(p, "a", 1), swapPlaces(p, "b", -1), swapPlaces(p, "x", 1)], [false, false, false]);
});

test("an edge is pulled in whole frames, out only as far as the file goes and the next video leaves room", () => {
  const p = { frame_rate: 25, video_clips: [clip("a", 1, 2, { in_sec: 3, file_sec: 10 }), clip("b", 4, 2)] }, [a] = p.video_clips;
  assert.deepEqual(roomOf(p, a), [1, 1]);
  assert.equal(trim(p, "a", "out", 9), true);
  assert.deepEqual([a.start_sec, a.dur_sec, a.in_sec], [1, 3, 3]);
  assert.equal(trim(p, "a", "in", -9), true);
  assert.deepEqual([a.start_sec, a.dur_sec, a.in_sec], [0, 4, 2]);
  assert.equal(trim(p, "a", "in", 1.01), true);
  assert.deepEqual([a.start_sec, a.dur_sec, a.in_sec], [1, 3, 3]);
  trim(p, "a", "out", -99);
  assert.ok(a.dur_sec >= 0.05 && a.dur_sec < 0.1);
  assert.equal(trim(p, "b", "out", 1), false, "its file ends there");
  const still = { video_clips: [clip("p", 0, 2, { media: { filename: "p.png" } })] };
  assert.equal(trim(still, "p", "out", 30), true, "a picture lasts as long as it is wanted");
});

test("a split makes two videos that play on without a jump; none at the very edge", () => {
  const p = row(), second = split(p, "b", 5);
  assert.deepEqual(at(p), [["a", 0, 4, 0], ["b", 4, 1, 0], ["b", 5, 3, 1], ["c", 8, 4, 0]]);
  assert.equal(p.video_clips.at(-1), second);
  assert.deepEqual([split(p, "b", 4), split(p, "b", 5), split(p, "c", 3), split(p, "x", 1)], [false, false, false, false]);
});

test("slipping changes what is shown, never past the file; removing leaves the others in place", () => {
  const p = { video_clips: [clip("a", 0, 2, { file_sec: 5 }), clip("b", 2, 2)] }, [a] = p.video_clips;
  assert.equal(slip(p, "a", 99), true);
  assert.deepEqual([a.start_sec, a.dur_sec, a.in_sec, slip(p, "a", 1), slip(p, "b", 1)], [0, 2, 3, false, false]);
  assert.deepEqual([removeClips(p, ["a"]), removeClips(p, ["a"]), at(p)], [true, false, [["b", 2, 2, 0]]]);
});

test("the video on screen, the one after it, and how long the timeline is", () => {
  const p = { num_frames_per_scene: 100, frame_rate: 25, scenes: [{ id: "s" }, { id: "t" }], video_clips: [clip("a", 0, 2), clip("b", 2, 2), clip("c", 5, 1)] };
  assert.deepEqual([0, 2, 4.5, 6, 7].map((t) => clipAt(p, t)?.id), ["a", "b", undefined, "c", undefined]);
  assert.deepEqual([nextTo(p, p.video_clips[0]).id, nextTo(p, p.video_clips[1])], ["b", null]);
  assert.deepEqual([totalSeconds(p), totalSeconds({ ...p, video_clips: [] }), totalSeconds({ ...p, audio_tracks: [{ kind: "detached", start_sec: 6, source_dur: 3 }] })], [6, 8, 9]);
  assert.deepEqual([clipAt(null, 0), cutSeconds(null), clipsOf(null)], [null, 0, []]);
});
