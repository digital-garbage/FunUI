import test from "node:test";
import assert from "node:assert/strict";
import { detachLegacyAudio, hasEmbeddedAudio, moveLane, removeTrack, splitTrack, trimLane, separate, syncSeparated } from "../audio.js";

import { removeScene, slip, split, trimLeft } from "../edits.js";
import { totalSeconds } from "../scenes.js";

const media = { filename: "a.mp4", subfolder: "", type: "output" };
const proj = () => ({ num_frames_per_scene: 50, frame_rate: 25, scenes: [{ id: "a", text: "" }, { id: "b", text: "", audio_volume: 0.5 }, { id: "v", source: { type: "video", media_ref: "m1" }, source_dur: 3 }],
  scene_renders: { a: { media, inSec: 0 }, b: { media, inSec: 1 } }, audio_tracks: [] });

test("only a clip with a render or a bin video has sound to pull out", () => {
  const p = proj();
  assert.equal(hasEmbeddedAudio(p.scenes[0], p), true);
  assert.equal(hasEmbeddedAudio(p.scenes[2], p), true);
  assert.equal(hasEmbeddedAudio({ id: "x" }, p), false);
  assert.equal(separate(p, "x"), false);
});

test("separate: the lane takes the clip's sound, place and volume; the clip goes quiet; a second time does nothing", () => {
  const p = proj();
  const lane = separate(p, "b");
  assert.deepEqual([lane.kind, lane.scene_id, lane.start_sec, lane.source_in_sec, lane.source_dur, lane.volume, lane.label], ["detached", undefined, 2, 1, 2, 0.5, "S2 audio"]);
  assert.deepEqual(lane.pinned_media, media);
  assert.deepEqual([p.scenes[1].audio_separated, p.scenes[1].audio_volume], [undefined, 0]);
  assert.equal(separate(p, "b"), false);
});

test("a bin video clip's lane points at the bin file", () => {
  const p = proj();
  const lane = separate(p, "v");
  assert.deepEqual([lane.pinned_bin_ref, lane.pinned_media, lane.source_dur, lane.label], ["m1", null, 3, "V3 audio"]);
});

test("removing the lane leaves the clip in place and silent", () => {
  const p = proj();
  const lane = separate(p, "b");
  assert.equal(removeTrack(p, lane.id), true);
  assert.deepEqual([p.scenes[1].audio_separated, p.scenes[1].audio_volume, p.audio_tracks.length], [undefined, 0, 0]);
  assert.equal(removeTrack(p, "nope"), false);
});

test("a detached track survives moving, trimming, splitting, and deleting its source video", () => {
  const p = proj();
  p.scenes[2].source_dur = 5;
  const lane = separate(p, "v");
  const saved = { ...lane };
  p.scenes.unshift({ id: "n", text: "" });
  syncSeparated(p);
  assert.ok(trimLeft(p, "v", 1));
  assert.ok(slip(p, "v", 0.5));
  assert.ok(split(p, "v", 49));
  assert.deepEqual(p.scenes.filter(s => s.source?.type === "video").map(s => s.audio_volume), [0, 0]);
  for (const scene of [...p.scenes]) removeScene(p, scene.id);
  syncSeparated(p);
  assert.deepEqual(p.audio_tracks, [saved]);
  assert.equal(totalSeconds(p), saved.start_sec + saved.source_dur);
});

test("detached audio moves, trims and splits on its own timeline", () => {
  const p = proj();
  const lane = separate(p, "b");
  moveLane(p, lane.id, -9);
  moveLane(p, lane.id, 1);
  assert.equal(lane.start_sec, 1);
  assert.equal(trimLane(p, lane.id, "out", 5), false);
  assert.equal(trimLane(p, lane.id, "in", 0.5), true);
  const tail = splitTrack(p, lane.id, 2);
  assert.deepEqual([lane.source_dur, tail.start_sec, tail.source_in_sec, tail.source_dur], [0.5, 2, 2, 1]);
  assert.equal(p.scenes[1].audio_volume, 0);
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


test("legacy audio with no saved source recovers the clip file without following its future edits", () => {
  const p = proj();
  p.scenes[1].audio_separated = true;
  p.audio_tracks = [{ id: "legacy", kind: "separated", scene_id: "b", offset_sec: 0.25 }];
  assert.equal(detachLegacyAudio(p), true);
  removeScene(p, "b");
  const [track] = p.audio_tracks;
  assert.deepEqual([track.kind, track.pinned_media, track.start_sec, track.source_in_sec], ["detached", media, 2.25, 1]);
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
