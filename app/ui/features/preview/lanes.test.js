import test from "node:test";
import assert from "node:assert/strict";
import { laneSource } from "./lanes.js";
import { laneGain } from "../../shell/gain.js";
import { splitTrack } from "../../shell/audio.js";

test("a file lane plays from its in-point; a separated lane from its pinned bin file or a render; none without a source", () => {
  assert.deepEqual(laneSource({ media_ref: "m", source_in_sec: 1, source_dur: 2 }), { url: "/fun/api/media/m/file", from: 1, dur: 2 });
  assert.deepEqual(laneSource({ kind: "separated", pinned_bin_ref: "v", pinned_in_sec: 0.5, pinned_dur: 3 }), { url: "/fun/api/media/v/file", from: 0.5, dur: 3 });
  assert.match(laneSource({ kind: "separated", pinned_media: { filename: "a b.mp4", type: "output" }, pinned_dur: 1 }).url, /^\/view\?filename=a%20b\.mp4&subfolder=&type=output$/);
  assert.equal(laneSource({ kind: "separated" }), null);
  assert.equal(laneSource({}), null);
});

test("a lane is quieter while it fades in and out, never louder than the monitor goes", () => {
  const t = { volume: 0.8, fade_in_sec: 2, fade_out_sec: 4 };
  const at = (within) => Math.round(laneGain(t, within, 10) * 100) / 100;
  assert.deepEqual([at(0), at(1), at(3), at(8), at(10), at(11)], [0, 0.4, 0.8, 0.4, 0, 0]);
  assert.equal(laneGain({ volume: 2 }, 1, 10), 1);
  assert.equal(laneGain({ fade_out_sec: 30, fade_in_sec: "junk" }, 0, 2), 1, "a fade longer than the sound falls over the whole of it");
});

test("splitting a lane leaves the fade in on the first half and the fade out on the second", () => {
  const p = { audio_tracks: [{ id: "t", media_ref: "m", start_sec: 0, source_dur: 10, fade_in_sec: 1, fade_out_sec: 2 }] };
  const tail = splitTrack(p, "t", 4);
  assert.deepEqual([p.audio_tracks[0].fade_in_sec, p.audio_tracks[0].fade_out_sec, tail.fade_in_sec, tail.fade_out_sec], [1, undefined, undefined, 2]);
});
