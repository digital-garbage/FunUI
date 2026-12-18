import test from "node:test";
import assert from "node:assert/strict";
import keys from "../keys/index.js";
import audio from "./index.js";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { separate } from "../../shell/audio.js";

test("Delete on selected separated audio keeps the video and makes it silent", () => {
  const pr = { scenes: [{ id: "v", text: "", source: { type: "video", media_ref: "file" }, source_dur: 3 }], frame_rate: 25, num_frames_per_scene: 75 };
  const track = separate(pr, "v");
  const bindings = {};
  const app = { project: { project: pr, edit: (fn) => fn(pr) }, selection: { ids: ["v"], focus: "v" }, timelineAudio: `t:${track.id}`,
    keys: { bind: (key, fn) => { bindings[key] = fn; return () => {}; } }, say() {}, playhead: { at: 0 } };
  keys.setup({ app });
  bindings.delete();
  assert.equal(pr.scenes.length, 1);
  assert.equal(pr.scenes[0].audio_volume, 0);
  assert.equal(pr.scenes[0].audio_separated, false);
  assert.equal(pr.audio_tracks.length, 0);
  assert.equal(app.timelineAudio, null);
});

test("Delete on original audio mutes only its clip", () => {
  const pr = { scenes: [{ id: "v", audio_volume: 1 }, { id: "other" }] };
  const bindings = {};
  const app = { project: { project: pr, edit: (fn) => fn(pr) }, selection: { ids: ["v"], focus: "v" }, timelineAudio: "a:v",
    keys: { bind: (key, fn) => { bindings[key] = fn; return () => {}; } }, say() {}, playhead: { at: 0 } };
  keys.setup({ app });
  bindings.delete();
  assert.equal(pr.scenes.length, 2);
  assert.equal(pr.scenes[0].audio_volume, 0);
});


test("Delete on original audio also removes its separated track", () => {
  const pr = { scenes: [{ id: "v", source: { type: "video", media_ref: "file" }, source_dur: 3 }], frame_rate: 25, num_frames_per_scene: 75 };
  separate(pr, "v");
  const bindings = {};
  const app = { project: { project: pr, edit: (fn) => fn(pr) }, selection: { ids: ["v"], focus: "v" }, timelineAudio: "a:v",
    keys: { bind: (key, fn) => { bindings[key] = fn; return () => {}; } }, say() {}, playhead: { at: 0 } };
  keys.setup({ app }); bindings.delete();
  assert.equal(pr.scenes.length, 1);
  assert.equal(pr.scenes[0].audio_volume, 0);
  assert.equal(pr.audio_tracks.length, 0);
});


test("Separate audio acts on the selected Original audio rather than the previous video selection", () => {
  const dom = setupDom();
  try {
    const pr = { scenes: ["a", "b"].map((id) => ({ id, source: { type: "video", media_ref: id }, source_dur: 3 })),
      frame_rate: 25, num_frames_per_scene: 75 };
    const app = { project: { project: pr, edit: (fn) => fn(pr) }, selection: { ids: ["a"], focus: "a" },
      timelineAudio: "a:b", on: () => () => {} };
    const host = dom.window.document.body;
    audio.setup({ host, app });
    host.querySelector('[aria-label="Separate audio into its own track"]').click();
    assert.deepEqual(pr.audio_tracks.map((track) => track.scene_id), ["b"]);
    assert.equal(pr.scenes[0].audio_separated, undefined);
  } finally {
    dom.window.close();
    teardownDom();
  }
});
