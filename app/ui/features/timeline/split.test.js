import test from "node:test";
import assert from "node:assert/strict";
import { splitAtSelection } from "./index.js";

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

test("splitting selected Original audio pulls it off the video and splits only the sound", () => {
  const p = project();
  assert.equal(splitAtSelection(p, 2, { audio: "a:v", ids: [], grid }), true);
  assert.equal(p.scenes.length, 1);
  assert.equal(p.scenes[0].audio_volume, 0);
  assert.deepEqual(p.audio_tracks.slice(1).map(t => [t.kind, t.start_sec, t.source_in_sec, t.source_dur]),
    [["detached", 0, 0, 2], ["detached", 2, 2, 2]]);
});
