import test from "node:test";
import assert from "node:assert/strict";
import { splitAtSelection } from "./index.js";
import { tracksLanes } from "../audio/tracks.js";

const project = () => ({ num_frames_per_scene: 100, frame_rate: 25,
  scenes: [{ id: "s", text: "" }], video_clips: [{ id: "v", media_ref: "source", start_sec: 0, dur_sec: 4, in_sec: 0, file_sec: 4, effects: {} }],
  audio_tracks: [{ id: "a", kind: "overlay", media_ref: "sound", start_sec: 0, source_in_sec: 0, source_dur: 4 }],
  overlay_tracks: [{ id: "o", kind: "text", text: "Title", start_sec: 0, duration_sec: 4 }],
});

test("Split cuts all intersecting tracks only when timeline selection is empty", () => {
  const p = project();
  assert.equal(splitAtSelection(p, 2, { clips: [] }), true);
  assert.deepEqual([p.video_clips.length, p.audio_tracks.length, p.overlay_tracks.length], [2, 2, 2]);
  assert.equal(p.audio_tracks[1].source_in_sec, 2);
  assert.equal(p.overlay_tracks[1].start_sec, 2);
});

test("Split leaves the other tracks alone when audio, video, or an overlay is selected", () => {
  for (const [selected, counts] of [
    [{ audio: "t:a", clips: ["v"] }, [1, 2, 1]],
    [{ clips: ["v"] }, [2, 1, 1]],
    [{ overlay: "o:o", clips: ["v"] }, [1, 1, 2]],
    [{ clips: ["other"] }, [1, 1, 1]],
    [{ scenes: ["s"] }, [2, 1, 1]],           // a scene cannot be cut: the video there is
  ]) {
    const p = project();
    splitAtSelection(p, 2, { ...selected });
    assert.equal(p.scenes.length, 1);
    assert.deepEqual([p.video_clips.length, p.audio_tracks.length, p.overlay_tracks.length], counts);
  }
});

test("the halves of a clip that fades do not fade at the cut", () => {
  const p = project();
  p.video_clips[0].effects = { fade_in: 1, fade_out: 1.5, zoom: "in" };
  assert.equal(splitAtSelection(p, 2, { clips: ["v"] }), true);
  assert.deepEqual(p.video_clips.map((s) => s.effects), [{ fade_in: 1, zoom: "in" }, { fade_out: 1.5, zoom: "in" }]);
});

test("embedded sound stays on its video and the independent audio lanes are numbered", () => {
  const p = project();
  assert.equal(splitAtSelection(p, 2, { clips: ["v"] }), true);
  assert.equal(p.video_clips.length, 2);
  assert.deepEqual(p.video_clips.map(s => s.audio_volume), [undefined, undefined]);
  assert.equal(p.audio_tracks.length, 1);
  assert.equal(tracksLanes(p)[0].label, "Audio 1");
  splitAtSelection(p, 2, { audio: "t:a", clips: [] });
  assert.deepEqual(tracksLanes(p).map(lane => [lane.label, lane.clips.length]), [["Audio 1", 2]]);
});

test("the playhead goes to the new end when the clips behind it are removed, and a lane that is gone after Undo is no longer picked", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  const { createPlayhead } = await import("../../shell/playhead.js");
  setupDom();
  try {
    const stage = [(await import("./index.js")).default].flat()[0];
    const doc = { frame_rate: 24, num_frames_per_scene: 48, scenes: [{ id: "a", text: "" }, { id: "b", text: "" }], audio_tracks: [{ id: "t", kind: "detached" }] };
    let hear;
    const app = { project: { project: doc, edit: (fn) => fn(doc) }, selection: { ids: ["a"], focus: "a", clips: [], clip: null }, playhead: createPlayhead(), timelineSelection: { audio: "t:t", overlay: null }, on: (fn) => { hear = fn; return () => {}; } };
    const off = stage.setup({ host: document.body, app });
    app.playhead.set(3.5);
    doc.scenes.pop(); doc.audio_tracks = [];
    hear("change");
    assert.equal(app.playhead.at, 2);
    assert.equal(app.timelineSelection.audio, "t:t");
    hear("step");
    assert.equal(app.timelineSelection.audio, null);
    app.playhead.set(3); hear("change");
    assert.equal(app.playhead.at, 3, "put past the end by hand, it stays");
    off();
  } finally { teardownDom(); }
});
