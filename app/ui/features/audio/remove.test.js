import test from "node:test";
import assert from "node:assert/strict";
import keys from "../keys/index.js";
import audio from "./index.js";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { separate } from "../../shell/audio.js";

const clip = (id, i = 0) => ({ id, media_ref: id, start_sec: 3 * i, dur_sec: 3, in_sec: 0 });

test("Delete on selected separated audio keeps the video and makes it silent", () => {
  const pr = { scenes: [], video_clips: [clip("v")], frame_rate: 25 };
  const track = separate(pr, "v");
  const bindings = {};
  const app = { project: { project: pr, edit: (fn) => fn(pr), addMade: (fn) => fn(pr) }, selection: { ids: [], clips: ["v"], clip: "v" }, timelineSelection: { audio: `t:${track.id}` },
    keys: { bind: (key, fn) => { bindings[key] = fn; return () => {}; } }, say() {}, playhead: { at: 0 } };
  keys.setup({ app });
  bindings.delete();
  assert.equal(pr.video_clips.length, 1);
  assert.equal(pr.video_clips[0].audio_volume, 0);
  assert.equal(pr.audio_tracks.length, 0);
  assert.equal(app.timelineSelection.audio, null);
});

test("Separate audio saves the sound of the selected Video clip", async () => {
  const dom = setupDom();
  try {
    const pr = { scenes: [], video_clips: ["a", "b"].map(clip), frame_rate: 25 };
    const app = { project: { project: pr, edit: (fn) => fn(pr), addMade: (fn) => fn(pr) }, selection: { ids: [], clips: ["b"], clip: "b" },
      timelineSelection: { audio: null }, on: () => () => {}, say() {},
      api: { extractAudio: async (source) => { assert.deepEqual(source, { media_id: "b" }); return { media: { id: "audio-b" } }; } } };
    const host = dom.window.document.body;
    audio.setup({ host, app });
    host.querySelector('[aria-label="Separate audio into its own track"]').click();
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(pr.audio_tracks.map((track) => track.pinned_bin_ref), ["audio-b"]);
    assert.deepEqual(pr.video_clips.map((k) => k.audio_volume), [undefined, 0]);
    host.replaceChildren();
    audio.setup({ host, app });
    assert.equal(host.querySelector('[aria-label="Remove selected audio"]').disabled, true);
  } finally {
    dom.window.close();
    teardownDom();
  }
});

test("the archive button keeps the picked sound, not the clips", async () => {
  const dom = setupDom();
  try {
    const { default: selected } = await import("../render/selected.js");
    const kept = [], said = [], pr = { name: "Trip", scenes: [], audio_tracks: [{ id: "t1", kind: "detached", label: "S1 audio", pinned_bin_ref: "s1" }, { id: "t2", kind: "detached", pinned_media: { filename: "x.mp4" } }] };
    const app = { project: { project: pr }, selection: { ids: [], clips: [], clip: null }, timelineSelection: { audio: "t:t1" }, dom: {}, on: () => () => {}, say: (w) => said.push(w),
      api: { soundToBin: async (id, name) => { kept.push(id, name); return { media: { id, name } }; } } };
    const host = dom.window.document.body, button = () => host.querySelector('[aria-label="Keep the selected audio in the media bin, under Exports"]');
    const off = selected.setup({ host, app });
    button().click();
    await new Promise((r) => setTimeout(r, 0));
    assert.deepEqual([kept, said], [["s1", "Trip S1 audio.m4a"], ["media"]]);
    if (off) off();
    host.replaceChildren();
    app.timelineSelection.audio = "t:t2";
    selected.setup({ host, app });
    assert.equal(button().disabled, true, "its sound is not a file of its own yet");
  } finally { dom.window.close(); teardownDom(); }
});

test("a separated sound kept as a render's file moves to its own file in every version Undo can reach, without a step of its own", async () => {
  const dom = setupDom();
  try {
    const lane = () => ({ id: "t", kind: "detached", start_sec: 0, source_in_sec: 0, source_dur: 2, pinned_media: { filename: "r.mp4" }, pinned_bin_ref: null });
    const versions = [{ id: "P", scenes: [], audio_tracks: [lane()] }, { id: "P", scenes: [], audio_tracks: [lane()] }];
    const project = { project: versions[0], edit: () => assert.fail("no step of Undo"), setField: () => assert.fail("the other versions too"), addMade: (fn) => versions.map((v) => fn(v))[0] };
    let go;
    const app = { project, selection: { ids: [], clips: [], clip: null }, timelineSelection: { audio: null }, on: () => () => {}, say() {}, api: { extractAudio: () => new Promise((r) => { go = r; }) } };
    audio.setup({ host: dom.window.document.body, app });
    project.project = versions[1];                    // Undo while the sound is taken out of its file
    go({ media: { id: "snd" } });
    await new Promise((r) => setImmediate(r));
    assert.deepEqual(versions.map((v) => [v.audio_tracks[0].pinned_bin_ref, v.audio_tracks[0].pinned_media]), [["snd", null], ["snd", null]]);
  } finally { teardownDom(); }
});
