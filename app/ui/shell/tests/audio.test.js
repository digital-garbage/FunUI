import test from "node:test";
import assert from "node:assert/strict";
import { hasEmbeddedAudio, moveLane, removeTrack, splitTrack, trimLane, separate } from "../audio.js";
import { clipById, move, removeClips, slip, split, totalSeconds, trim } from "../clips.js";

const media = { filename: "a.mp4", subfolder: "", type: "output" };
const proj = () => ({ num_frames_per_scene: 50, frame_rate: 25, scenes: [], audio_tracks: [], video_clips: [
  { id: "a", start_sec: 0, dur_sec: 2, in_sec: 0, file_sec: 2, media }, { id: "b", start_sec: 2, dur_sec: 2, in_sec: 1, file_sec: 5, media, audio_volume: 0.5 },
  { id: "v", start_sec: 4, dur_sec: 3, in_sec: 0, file_sec: 5, media_ref: "m1" }] });

test("a video has sound to pull out until it is silent or left out", () => {
  const p = proj();
  assert.deepEqual(["a", "v", "x"].map((id) => hasEmbeddedAudio(clipById(p, id))), [true, true, false]);
  assert.deepEqual([{ audio_volume: 0 }, { excluded: true }, { media_ref: null }].map((more) => hasEmbeddedAudio({ ...clipById(p, "v"), ...more })), [false, false, false]);
  assert.equal(separate(p, "x"), false);
});

test("separate: the lane takes the video's sound, place and volume; the video goes quiet; a second time does nothing", () => {
  const p = proj(), lane = separate(p, "b");
  assert.deepEqual([lane.kind, lane.start_sec, lane.source_in_sec, lane.source_dur, lane.volume, lane.label], ["detached", 2, 1, 2, 0.5, "Video 2 audio"]);
  assert.deepEqual([lane.pinned_media, clipById(p, "b").audio_volume], [media, 0]);
  assert.equal(separate(p, "b"), false);
  const bin = separate(p, "v");
  assert.deepEqual([bin.pinned_bin_ref, bin.pinned_media, bin.source_dur, bin.label], ["m1", null, 3, "Video 3 audio"]);
});

test("removing the lane leaves the video in place and silent", () => {
  const p = proj(), lane = separate(p, "b");
  assert.equal(removeTrack(p, lane.id), true);
  assert.deepEqual([clipById(p, "b").audio_volume, p.audio_tracks.length], [0, 0]);
  assert.equal(removeTrack(p, "nope"), false);
});

test("a separated sound stays as it is while its video is moved, trimmed, slipped, split and removed", () => {
  const p = proj(), lane = separate(p, "v"), saved = { ...lane };
  assert.ok(move(p, ["v"], 1) && trim(p, "v", "in", 1) && slip(p, "v", 0.5) && split(p, "v", 7));
  assert.deepEqual(p.video_clips.filter((k) => k.media_ref).map((k) => k.audio_volume), [0, 0]);
  removeClips(p, p.video_clips.map((k) => k.id));
  assert.deepEqual(p.audio_tracks, [saved]);
  assert.equal(totalSeconds(p), saved.start_sec + saved.source_dur);
});

test("detached audio moves, trims and splits on its own timeline", () => {
  const p = proj(), lane = separate(p, "b");
  moveLane(p, lane.id, -9);
  moveLane(p, lane.id, 1);
  assert.equal(lane.start_sec, 1);
  assert.equal(trimLane(p, lane.id, "out", 5), false);
  assert.equal(trimLane(p, lane.id, "in", 0.5), true);
  const tail = splitTrack(p, lane.id, 2);
  assert.deepEqual([lane.source_dur, tail.start_sec, tail.source_in_sec, tail.source_dur], [0.5, 2, 2, 1]);
  assert.equal(clipById(p, "b").audio_volume, 0);
});

test("a file lane slides and trims on its own numbers", () => {
  const p = { audio_tracks: [{ id: "f", kind: "overlay", media_ref: "m", start_sec: 1, source_in_sec: 0, source_dur: 4 }] };
  moveLane(p, "f", -9);
  assert.equal(p.audio_tracks[0].start_sec, 0);
  assert.equal(trimLane(p, "f", "in", 1), true);
  assert.deepEqual([p.audio_tracks[0].source_in_sec, p.audio_tracks[0].source_dur, p.audio_tracks[0].start_sec], [1, 3, 1]);
  assert.equal(trimLane(p, "f", "in", -5), true);
  assert.deepEqual([p.audio_tracks[0].source_in_sec, p.audio_tracks[0].start_sec], [0, 0]);
  trimLane(p, "f", "out", -9);
  assert.equal(p.audio_tracks[0].source_dur, 0.1);
});

test("splitTrack cuts a file lane in two where the playhead is; separated lanes and cuts at the edge are refused", () => {
  const p = { audio_tracks: [{ id: "f", kind: "overlay", media_ref: "m", start_sec: 1, source_in_sec: 2, source_dur: 4, volume: 0.5 }, { id: "s", kind: "separated", pinned_dur: 3 }] };
  assert.equal(splitTrack(p, "f", 1.01), false);
  const tail = splitTrack(p, "f", 3);
  assert.deepEqual([p.audio_tracks[0].source_dur, tail.start_sec, tail.source_in_sec, tail.source_dur, tail.volume], [2, 3, 4, 2, 0.5]);
  assert.equal(splitTrack(p, "s", 1), false);
});


test("a half of a split sound that ends up on the other half gets a lane of its own", () => {
  for (const [how, edit] of Object.entries({ move: (p, x) => moveLane(p, x.id, -1), "trim in": (p, x) => trimLane(p, x.id, "in", -1) })) {
    const p = { scenes: [], audio_tracks: [{ id: "a", kind: "detached", start_sec: 0, source_in_sec: 0, source_dur: 4 }] };
    const tail = splitTrack(p, "a", 2), lane = (t) => t.lane_id || t.id;
    assert.equal(lane(p.audio_tracks[0]), lane(tail));
    edit(p, tail);
    assert.notEqual(lane(p.audio_tracks[0]), lane(tail), how);
  }
  const p = { scenes: [], audio_tracks: [{ id: "a", kind: "detached", start_sec: 0, source_in_sec: 0, source_dur: 4 }] }, tail = splitTrack(p, "a", 2);
  moveLane(p, tail.id, 1);
  assert.equal(p.audio_tracks[0].lane_id, tail.lane_id, "moved away it stays on the lane");
  trimLane(p, "a", "out", 9);
  assert.notEqual(p.audio_tracks[0].lane_id, tail.lane_id);
});
