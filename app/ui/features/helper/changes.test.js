import test from "node:test";
import assert from "node:assert/strict";
import { aboutAction, actionFailed, applyAction } from "./window.js";
import { aboutProject, factsOf, timelineOf } from "./changes.js";
import { watched } from "./revert.js";

const copy = (v) => JSON.parse(JSON.stringify(v));
const slots = [{ id: "z", node: "FunUI Size", inputs: { width: 768, height: 512 }, roles: [{ at: "project.video", input: "width", sides: [32, 256, 2048] }, { at: "project.video", input: "height", sides: [32, 256, 2048] },
  { at: "project.video", drives: "frames", input: "length", grid: [8, 1] }, { at: "assets.first_frame" }, { at: "assets.reference_1" }] }];
const clip = (id, scene_id, start, dur, more = {}) => ({ id, scene_id, start_sec: start, dur_sec: dur, in_sec: 0, file_sec: 6, media: { filename: `${id}.mp4` }, media_ref: null, effects: {}, video_transition: "", transition_frames: null, audio_volume: 1, excluded: false, ...more });

function world() {
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 97, video: {}, scenes: [{ id: "a", text: "one", references: ["r1"], first_frame: "f1", guide_frames: [{ media: "g1", at: 1, strength: 1 }] }, { id: "b", text: "two", references: [] }, { id: "c", text: "three" }],
    scene_renders: { b: { media: { filename: "v2.mp4" } } }, video_clips: [clip("v1", "a", 0, 4), clip("v2", "b", 4, 4)],
    audio_tracks: [{ id: "t1", kind: "overlay", media_ref: "s1", start_sec: 0, source_in_sec: 0, source_dur: 10, volume: 1, label: "rain.mp3" }],
    overlay_lanes: [{ id: "l1", label: "Overlay 1" }], overlay_tracks: [{ id: "o1", kind: "text", lane_id: "l1", text: "Hello", start_sec: 1, duration_sec: 3, x: 0.5, y: 0.5, font_size: 42, color: "#ffffff" }] };
  const project = { project: doc, edit: (fn) => fn(doc) }, ps = { slots: () => slots, currentValues: () => ({}) }, picked = [];
  const app = { project, pipeline: ps, playhead: { at: 2 }, selection: { pick: (id) => picked.push(id) }, dom: { length: async (kind) => (kind === "video" ? 5 : 30) },
    api: { media: async () => ({ media: [{ id: "p1", name: "beach.png", kind: "image", added: 1 }, { id: "m1", name: "drone.mp4", kind: "video", added: 2, tags: ["sea"] }] }),
      renderLibrary: async () => ({ effects: [{ id: "blur" }, { id: "reset" }], video_transitions: [{ id: "crossfade", type: "xfade", param: { default: 16 } }] }) } };
  const items = new Map();
  timelineOf(doc, items);
  const ev = (tool, args) => ({ tool, args });
  /** Makes the change, checks that its Undo gives back what was there, and leaves it made. */
  const make = async (tool, args) => {
    const was = copy(doc), { result, undo } = await watched([tool], { project, ps, api: app.api }, () => applyAction(project, ev(tool, args), ps, app.api, app, null, items));
    if (undo) {
      const made = copy(doc);
      assert.deepEqual(await undo(), { said: "undone", left: false }, `${tool} ${JSON.stringify(args)}`);
      const drop = (d) => copy({ ...d, before_all: undefined });
      assert.deepEqual(drop(doc), drop(was), `Undo of ${tool} ${JSON.stringify(args)}`);
      Object.keys(doc).forEach((k) => delete doc[k]); Object.assign(doc, made);
    }
    return result;
  };
  return { doc, app, items, make, picked, about: (tool, args) => aboutAction(project, ev(tool, args), app.api, null, items, app), row: () => copy(doc.video_clips).sort((x, y) => x.start_sec - y.start_sec).map((k) => [items.get(k.id) || k.id, k.start_sec, k.dur_sec]) };
}

test("the model reads what is on the timeline, each item under a name that stays with it", () => {
  const w = world(), text = aboutProject(w.app, w.items);
  assert.match(text, /Size: 768x512\./);
  assert.match(text, /V1 \(video, 0\.00 to 4\.00 s\): video of scene 1\nV2 \(video, 4\.00 to 8\.00 s\): video of scene 2\nA1 \(sound, 0\.00 to 10\.00 s\): "rain\.mp3"\nO1 \(text, 1\.00 to 4\.00 s\): "Hello", middle at x 0\.5, y 0\.5, font size 42, #ffffff\nThe playhead is at 2\.00 s\./);
  w.doc.video_clips = [clip("new", null, 0, 1), w.doc.video_clips[1]];
  assert.deepEqual(timelineOf(w.doc, w.items).map((x) => x.id), ["V3", "V2", "A1", "O1"]);
  assert.match(aboutProject({ project: { project: { scenes: [] } } }, new Map()), /On the timeline:\n\(nothing yet\)$/);
});

test("the backend gets the files newest first, the effects and what the model in use takes", async () => {
  const w = world(), f = await factsOf(w.app, w.items);
  assert.deepEqual(f.media.map((m) => m.id), ["m1", "p1"]);
  assert.deepEqual([f.takes, f.size.width, f.library.effects], [["reference", "first_frame"], { input: "width", step: 32, min: 256, max: 2048 }, [{ id: "blur" }]]);
  assert.equal(f.playhead, 2);
  assert.deepEqual(f.timeline[0], { id: "V1", kind: "video", start: 0, end: 4 });
  const bare = await factsOf({ project: { project: { scenes: [] } }, api: { media: async () => { throw new Error("down"); } } }, new Map());
  assert.deepEqual([bare.media, bare.timeline, bare.library, bare.size], [[], [], { effects: [], video_transitions: [] }, {}]);
});

test("scenes are removed, duplicated, left out and moved, and no video moves with them", async () => {
  const w = world(), before = w.row(), order = () => w.doc.scenes.map((s) => s.text);
  assert.match((await w.about("arrange_scenes", { action: "remove", scenes: [2] })).join(), /Scene 2: two,Their videos stay on the timeline/);
  assert.equal(await w.make("arrange_scenes", { action: "move", scenes: [3], after: 0 }), "1 scene moved");
  assert.deepEqual(order(), ["three", "one", "two"]);
  await w.make("arrange_scenes", { action: "move", scenes: [1, 2], after: 3 });
  assert.deepEqual(order(), ["two", "three", "one"]);
  await w.make("arrange_scenes", { action: "duplicate", scenes: [1], after: 1 });
  assert.deepEqual(order(), ["two", "two", "three", "one"]);
  await w.make("arrange_scenes", { action: "duplicate", scenes: [3] });
  assert.deepEqual(order(), ["two", "two", "three", "one", "three"]);
  await w.make("arrange_scenes", { action: "leave_out", scenes: [1, 2] });
  assert.deepEqual(w.doc.scenes.map((s) => Boolean(s.excluded)), [true, true, false, false, false]);
  assert.equal(await w.make("arrange_scenes", { action: "remove", scenes: [1, 5] }), "2 scenes removed");
  assert.deepEqual([order(), w.row()], [["two", "three", "one"], before]);
  assert.ok(actionFailed(await w.make("arrange_scenes", { action: "remove", scenes: [9] })));
});

test("files go to one scene, to several, or to every scene and those still to come", async () => {
  const w = world(), s = (i) => w.doc.scenes[i];
  await w.make("set_scene_media", { use: "first_frame", how: "set", media: ["p1"], scenes: [2] });
  assert.deepEqual([s(0).first_frame, s(1).first_frame, s(2).first_frame, w.picked[0]], ["f1", "p1", undefined, "b"]);
  await w.make("set_scene_media", { use: "first_frame", how: "set", media: ["p2"] });
  assert.deepEqual([w.doc.scenes.map((x) => x.first_frame), w.doc.fixed_first_frame], [["p2", "p2", "p2"], "p2"]);
  await w.make("set_scene_media", { use: "first_frame", how: "remove", media: [] });
  assert.deepEqual([w.doc.scenes.map((x) => x.first_frame), w.doc.fixed_first_frame], [[null, null, null], null]);
  await w.make("set_scene_media", { use: "reference", how: "add", media: ["r2"] });
  assert.deepEqual([w.doc.scenes.map((x) => x.references), w.doc.every_references], [[["r1", "r2"], ["r2"], ["r2"]], ["r2"]]);
  await w.make("set_scene_media", { use: "reference", how: "remove", media: ["r1"], scenes: [1] });
  assert.deepEqual(s(0).references, ["r2"]);
  await w.make("set_scene_media", { use: "reference", how: "set", media: ["r3"] });
  assert.deepEqual([w.doc.scenes.map((x) => x.references), w.doc.every_references], [[["r3"], ["r3"], ["r3"]], ["r3"]]);
  await w.make("set_scene_media", { use: "reference", how: "remove", media: [] });
  assert.deepEqual([w.doc.scenes.map((x) => x.references), w.doc.every_references], [[[], [], []], []]);
  assert.ok(actionFailed(await w.make("set_scene_media", { use: "reference", how: "remove", media: ["zz"] })));
});

test("guide frames get a time and a strength, another scene's files are copied, and a full scene says so", async () => {
  const w = world();
  await w.make("set_scene_media", { use: "guide_frame", how: "add", media: ["g2"], scenes: [1], at_seconds: 0.5, strength: 0.4 });
  assert.deepEqual(w.doc.scenes[0].guide_frames, [{ media: "g2", at: 0.5, strength: 0.4 }, { media: "g1", at: 1, strength: 1 }]);
  await w.make("set_scene_media", { use: "everything", how: "set", scenes: [3], from_scene: 1 });
  const { id: _a, text: _b, ...third } = w.doc.scenes[2];
  assert.deepEqual([third.references, third.first_frame, third.guide_frames.length], [["r1"], "f1", 2]);
  w.doc.scenes[2].guide_frames[0].at = 3;
  assert.equal(w.doc.scenes[0].guide_frames[0].at, 0.5);                 // a copy, not the same picture
  w.doc.fixed_references = { pin: 1 };
  assert.match(await w.make("set_scene_media", { use: "reference", how: "set", media: Array.from({ length: 16 }, (_x, i) => `n${i}`), scenes: [2] }), /but 1 file found no free place/);
  assert.equal(w.doc.scenes[1].references.length, 15);
  assert.match(await w.make("set_scene_media", { use: "reference", how: "remove", media: ["pin"], scenes: [2] }), /^not changed: Pinned references stay/);
});

test("videos are moved, put in between, trimmed, cut and removed by name", async () => {
  const w = world();
  assert.deepEqual((await w.about("edit_timeline", { action: "move", items: ["V2"], start_seconds: 2 })).slice(1), ["This replaces a part of V1."]);
  assert.deepEqual(w.row(), [["V1", 0, 4], ["V2", 4, 4]]);              // asking changes nothing
  await w.make("edit_timeline", { action: "move", items: ["V2"], before: "V1" });
  assert.deepEqual(w.row(), [["V2", 0, 4], ["V1", 4, 4]]);
  await w.make("edit_timeline", { action: "move", items: ["V2"], before: "end" });
  assert.deepEqual(w.row(), [["V1", 0, 4], ["V2", 4, 4]]);
  await w.make("edit_timeline", { action: "trim", items: ["V1"], start_seconds: 1, end_seconds: 3 });
  assert.deepEqual(w.row()[0], ["V1", 1, 2]);
  assert.ok(actionFailed(await w.make("edit_timeline", { action: "trim", items: ["V2"], start_seconds: 4, end_seconds: 8 })));
  await w.make("edit_timeline", { action: "cut", items: ["V2", "A1"], at_seconds: 6 });
  timelineOf(w.doc, w.items);
  assert.deepEqual(w.row(), [["V1", 1, 2], ["V2", 4, 2], ["V3", 6, 2]]);
  assert.deepEqual(w.doc.audio_tracks.map((t) => [w.items.get(t.id), t.start_sec, t.source_dur]), [["A1", 0, 6], ["A2", 6, 4]]);
  await w.make("edit_timeline", { action: "remove", items: ["V1", "A2", "O1"] });
  assert.deepEqual([w.row().length, w.doc.audio_tracks.length, w.doc.overlay_tracks.length], [2, 1, 0]);
  assert.match(await w.make("edit_timeline", { action: "remove", items: ["V1"] }), /^not changed: that is not on the timeline any more/);
});

test("effects, transitions, volume and overlays are set to what was asked, and asking twice does not switch them off", async () => {
  const w = world(), [one] = w.doc.video_clips, sound = w.doc.audio_tracks[0];
  await w.make("edit_timeline", { action: "effect", items: ["V1"], effect: "reverse", value: 1 });
  assert.equal(w.doc.video_clips[0].effects.reverse, true);
  assert.ok(actionFailed(await w.make("edit_timeline", { action: "effect", items: ["V1"], effect: "reverse", value: 1 })));
  assert.equal(w.doc.video_clips[0].effects.reverse, true);
  await w.make("edit_timeline", { action: "effect", items: ["V1"], effect: "reverse", value: 0 });
  assert.equal(w.doc.video_clips[0].effects.reverse, false);
  await w.make("edit_timeline", { action: "effect", items: ["V1", "A1"], effect: "fade_in", value: 2 });
  assert.deepEqual([w.doc.video_clips[0].effects.fade_in, w.doc.audio_tracks[0].fade_in_sec], [2, 2]);
  await w.make("edit_timeline", { action: "volume", items: ["V1", "A1"], value: 0 });
  assert.deepEqual([w.doc.video_clips[0].audio_volume, w.doc.audio_tracks[0].volume], [0, 0]);
  await w.make("edit_timeline", { action: "transition", items: ["V1"], transition: "crossfade", value: 10 });
  assert.deepEqual([w.doc.video_clips[0].video_transition, w.doc.video_clips[0].transition_frames], ["xfade", 10]);
  assert.match(await w.make("edit_timeline", { action: "transition", items: ["V2"], transition: "crossfade", value: 10 }), /^not changed: no video follows/);
  await w.make("edit_timeline", { action: "transition", items: ["V1"], transition: "none" });
  assert.ok(!w.doc.video_clips[0].video_transition);
  await w.make("edit_timeline", { action: "leave_out", items: ["V1"] });
  assert.equal(w.doc.video_clips[0].excluded, true);
  await w.make("edit_timeline", { action: "change_overlay", items: ["O1"], text: "Bye", y: 0.9, reason: "r" });
  assert.deepEqual(w.doc.overlay_tracks[0], { id: "o1", kind: "text", lane_id: "l1", text: "Bye", start_sec: 1, duration_sec: 3, x: 0.5, y: 0.9, font_size: 42, color: "#ffffff" });
  await w.make("edit_timeline", { action: "move", items: ["A1", "O1"], start_seconds: 3 });
  assert.deepEqual([w.doc.audio_tracks[0].start_sec, w.doc.overlay_tracks[0].start_sec], [3, 4]);          // together, at their distance
  assert.ok(one && sound);
});

test("texts, pictures, sounds and videos are added where they were asked for", async () => {
  const w = world();
  await w.make("add_to_timeline", { kind: "text", text: "The end", y: 0.8, seconds: 2 });
  const made = w.doc.overlay_tracks[1];
  assert.deepEqual([made.text, made.start_sec, made.duration_sec, made.y, made.font_size], ["The end", 2, 2, 0.8, 42]);
  await w.make("add_to_timeline", { kind: "picture", media: "p1", name: "beach.png", at_seconds: 5 });
  assert.deepEqual([w.doc.overlay_tracks[2].media_ref, w.doc.overlay_tracks[2].start_sec], ["p1", 5]);
  await w.make("add_to_timeline", { kind: "sound", media: "s1", name: "rain.mp3", at_seconds: 1 });
  assert.deepEqual([w.doc.audio_tracks[1].start_sec, w.doc.audio_tracks[1].source_dur], [1, 30]);
  await w.make("add_to_timeline", { kind: "video", media: "m1", name: "drone.mp4" });
  await w.make("add_to_timeline", { kind: "video", media: "m1", name: "drone.mp4", before: "V2" });
  assert.deepEqual(w.row().map(([, at, long]) => [at, long]), [[0, 4], [4, 5], [9, 4], [13, 5]]);
  assert.deepEqual(await w.about("add_to_timeline", { kind: "video", media: "m1", at_seconds: 0 }), ["This replaces all of V1.", "This replaces a part of " + timelineOf(w.doc, w.items)[1].id + "."]);
  await w.make("add_to_timeline", { kind: "video", media: "m1", name: "drone.mp4", at_seconds: 0 });
  assert.equal(w.row()[0][2], 5);
});

test("the project's size lands on what the model takes, the length on its frames", async () => {
  const w = world();
  assert.equal(await w.make("set_project", { width: 1290, height: 720, frame_rate: 24, clip_seconds: 5 }), "Project set: width 1280, height 736, 24 frames per second, default scene length 5.04 s");
  assert.deepEqual([w.doc.video, w.doc.frame_rate, w.doc.num_frames_per_scene], [{ width: 1280, height: 736 }, 24, 121]);
  assert.match(applyAction(w.app.project, { tool: "set_project", args: { width: 512 } }, { slots: () => [{ roles: [] }] }), /^not changed: the pipeline takes no width/);
});

test("several timeline changes go in one batch, and an answer that came after another project was opened changes nothing", async () => {
  const w = world(), run = (args) => applyAction(w.app.project, { tool: "change_many", args }, w.app.pipeline, w.app.api, w.app, null, w.items);
  assert.equal(await run({ changes: [{ tool: "edit_timeline", args: { action: "trim", items: ["V1"], start_seconds: 0, end_seconds: 2 } }, { tool: "edit_timeline", args: { action: "volume", items: ["V2"], value: 0.5 } }] }), "2 changes made");
  assert.deepEqual([w.row()[0], w.doc.video_clips.find((k) => k.id === "v2").audio_volume], [["V1", 0, 2], 0.5]);
  const other = { id: "Q", scenes: [], video_clips: [] };
  w.app.dom.length = async () => { w.app.project.project = other; return 5; };
  assert.match(await applyAction(w.app.project, { tool: "add_to_timeline", args: { kind: "video", media: "m1", name: "x" } }, w.app.pipeline, w.app.api, w.app, null, w.items), /^not done: another project/);
  assert.deepEqual(other.video_clips, []);
});
