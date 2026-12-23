import test from "node:test";
import assert from "node:assert/strict";
import { splitAtSelection } from "./index.js";
import { tracksLanes } from "../audio/tracks.js";

const grid = { step: 1, base: 1 };
const project = () => ({ num_frames_per_scene: 100, frame_rate: 25,
  scenes: [{ id: "v", source: { type: "video", media_ref: "source" }, source_dur: 4 }],
  audio_tracks: [{ id: "a", kind: "overlay", media_ref: "sound", start_sec: 0, source_in_sec: 0, source_dur: 4 }],
  overlay_tracks: [{ id: "o", kind: "text", text: "Title", start_sec: 0, duration_sec: 4 }],
});

test("Split cuts all intersecting tracks only when timeline selection is empty", () => {
  const p = project();
  assert.equal(splitAtSelection(p, 2, { ids: [], grid }), true);
  assert.deepEqual([p.scenes.length, p.audio_tracks.length, p.overlay_tracks.length], [2, 2, 2]);
  assert.equal(p.audio_tracks[1].source_in_sec, 2);
  assert.equal(p.overlay_tracks[1].start_sec, 2);
});

test("Split leaves the other tracks alone when audio, video, or an overlay is selected", () => {
  for (const [selected, counts] of [
    [{ audio: "t:a", ids: ["v"] }, [1, 2, 1]],
    [{ ids: ["v"] }, [2, 1, 1]],
    [{ overlay: "o:o", ids: ["v"] }, [1, 1, 2]],
    [{ ids: ["other"] }, [1, 1, 1]],
  ]) {
    const p = project();
    splitAtSelection(p, 2, { ...selected, grid });
    assert.deepEqual([p.scenes.length, p.audio_tracks.length, p.overlay_tracks.length], counts);
  }
});

test("the halves of a clip that fades do not fade at the cut", () => {
  const p = project();
  p.scenes[0].effects = { fade_in: 1, fade_out: 1.5, zoom: "in" };
  assert.equal(splitAtSelection(p, 2, { ids: ["v"], grid }), true);
  assert.deepEqual(p.scenes.map((s) => s.effects), [{ fade_in: 1, zoom: "in" }, { fade_out: 1.5, zoom: "in" }]);
});

test("embedded sound stays on its video and the independent audio lanes are numbered", () => {
  const p = project();
  assert.equal(splitAtSelection(p, 2, { ids: ["v"], grid }), true);
  assert.equal(p.scenes.length, 2);
  assert.deepEqual(p.scenes.map(s => s.audio_volume), [undefined, undefined]);
  assert.equal(p.audio_tracks.length, 1);
  assert.equal(tracksLanes(p)[0].label, "Audio 1");
  splitAtSelection(p, 2, { audio: "t:a", ids: [], grid });
  assert.deepEqual(tracksLanes(p).map(lane => [lane.label, lane.clips.length]), [["Audio 1", 2]]);
});
