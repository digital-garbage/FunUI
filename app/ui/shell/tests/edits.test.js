import test from "node:test";
import assert from "node:assert/strict";
import { addScene, removeScene, restoreToPlan, reorder, resize, trimLeft, slip, split, nudge, dropMedia, withGuides, missingMedia, useForAll, referenceForAll } from "../edits.js";
import { seconds, segments } from "../scenes.js";

const mk = (extra = {}) => ({
  num_frames_per_scene: 97, frame_rate: 25, scene_renders: {},
  scenes: [{ id: "a", text: "A", source: { type: "empty" } }, { id: "b", text: "B", source: { type: "carry" } }],
  ...extra,
});

test("a new scene goes on the end, empty", () => {
  const p = mk();
  const sc = addScene(p, "carry");
  assert.deepEqual([p.scenes.length, sc.text, sc.source.type], [3, "", "carry"]);
});

test("removing a scene leaves nothing behind: no clip, no render", () => {
  const p = mk({ scene_renders: { b: { media: { filename: "x.mp4" }, inSec: 2 } } });
  removeScene(p, "b");
  assert.deepEqual(p.scenes.map((s) => s.id), ["a"]);
  assert.equal(p.scene_renders.b, undefined);
  removeScene(p, "a");
  assert.deepEqual([p.scenes, p.scene_renders], [[], {}]);
});

test("removing the root of a cut hands its prompt and source to the next cut", () => {
  const p = mk();
  const second = split(p, "a", 49);
  assert.ok(second);
  removeScene(p, "a");
  const left = p.scenes.find((s) => s.id === second.id);
  assert.deepEqual([left.cut_offset_frames, left.text, left.source.type], [0, "A", "empty"]);
});

test("a scene an earlier build took out of the plan can come back", () => {
  const p = mk();
  Object.assign(p.scenes[0], { excluded: true, removed_from_plan: true });
  restoreToPlan(p, "a");
  assert.deepEqual([p.scenes[0].excluded, p.scenes[0].removed_from_plan], [false, false]);
});
test("several picked clips move together and keep their order", () => {
  const p = {};
  assert.equal(reorder(p, ["c", "a"], 2, ["a", "b", "c", "d"]), true);
  assert.deepEqual(p.timeline_order, ["b", "d", "a", "c"]);
});

test("reordering the cut pins an order and never touches the plan", () => {
  const p = mk();
  assert.equal(reorder(p, "a", 1, ["a", "b"]), true);
  assert.deepEqual(p.timeline_order, ["b", "a"]);
  assert.equal(p.timeline_manually_ordered, true);
  assert.deepEqual(p.scenes.map((s) => s.id), ["a", "b"]);
  assert.equal(reorder(p, "b", 0, ["b", "a"]), false, "dropping where it already is changes nothing");
});

test("dragging an edge lands on the model's frame grid and pins the scene's own length", () => {
  const p = mk();
  assert.equal(resize(p, "a", 2), true);
  const a = p.scenes[0];
  assert.equal(a.frames_mode, "timeline");
  assert.equal(a.frames % 8, 1, "8k+1");
  assert.ok(Math.abs(seconds(a, p) - 2) < 0.3);
  assert.equal(resize(p, "a", seconds(a, p) + 0.01), false, "a nudge under the tolerance is nothing");
});

test("trimming the start begins later in the source and runs shorter", () => {
  const p = mk();
  assert.equal(trimLeft(p, "a", 1), true);
  const a = p.scenes[0];
  assert.ok(a.source_in > 0.5 && a.frames < 97);
  assert.equal(slip(p, "a", -100), true);
  assert.equal(a.source_in, 0, "never before the start of the source");
});

test("a split makes two clips of one unit that keep playing the same render", () => {
  const p = mk({ scene_renders: { a: { media: { filename: "x.mp4" }, inSec: 1, durationSec: 4 } } });
  const second = split(p, "a", 49);
  assert.equal(p.scenes.length, 3);
  assert.deepEqual([p.scenes[0].frames, second.frames, second.gen_unit_id, second.cut_offset_frames], [49, 49, "a", 49]);
  assert.equal(p.scene_renders[second.id].inSec, 1 + 49 / 25);
  assert.equal(p.scene_renders.a.durationSec, undefined);
  assert.deepEqual(segments(p).map((s) => s.id).slice(0, 2), ["a", second.id]);
  assert.equal(split(p, "a", 5), false, "no cut inside the first grid step");
});

test("a pause after a clip stays after its second half when it is split", () => {
  const p = { num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a", text: "", gap_after_sec: 1.25 }, { id: "b", text: "" }] };
  split(p, "a", 25);
  assert.deepEqual(p.scenes.map((s) => s.gap_after_sec || 0), [0, 1.25, 0]);
});

test("removing the first cut of a unit hands its takes to the clip that becomes the root", async () => {
  const { removeScene } = await import("../edits.js");
  const p = { scenes: [{ id: "a", text: "x", frames: 8 }, { id: "b", gen_unit_id: "a", cut_offset_frames: 8, frames: 8 }], scene_variants: { a: [{ promptId: "p" }] }, scene_renders: {} };
  removeScene(p, "a");
  assert.deepEqual(Object.keys(p.scene_variants), ["b"]);
});

test("clearReferences empties every scene's own list, keeps the pins, and says how many pictures were in use", async () => {
  const { clearReferences, allReferences } = await import("../edits.js");
  const p = { fixed_references: { a: 1 }, scenes: [{ id: "x", references: ["b", "c"] }, { id: "y", references: ["b"] }, { id: "z" }] };
  assert.equal(allReferences(p).size, 2);
  assert.equal(clearReferences(p), 2);
  assert.deepEqual([p.scenes.map((s) => s.references || []), p.fixed_references, clearReferences(p)], [[[], [], []], { a: 1 }, 0]);
});

test("nudge: a clip dropped later leaves a pause before it, dropped back it closes, and the first clip stays at zero", () => {
  const p = { frame_rate: 25, num_frames_per_scene: 50, scenes: [{ id: "a" }, { id: "b" }, { id: "c" }], scene_renders: {} };
  const at = (id) => segments(p).find((s) => s.id === id).start;
  assert.equal(at("b"), 2);
  assert.equal(nudge(p, "b", 3.5), true);
  assert.equal(p.scenes[0].gap_after_sec, 1.5);
  assert.equal(at("b"), 3.5);
  assert.equal(at("c"), 5.5);                               // what follows moves along
  assert.equal(nudge(p, "b", 3.5), false);                  // nothing changed
  assert.equal(nudge(p, "b", 1), true);                     // cannot start before the clip in front of it ends
  assert.equal(p.scenes[0].gap_after_sec, 0);
  assert.equal(nudge(p, "a", 4), false);                    // the first clip has nothing before it to hold a pause
});

test("removing the root of a cut hands over the pictures and prefix it has now, not those of the split", () => {
  const p = mk();
  Object.assign(p.scenes[0], { references: ["old"], first_frame: "f0", last_frame: "l0", anchor: "old prefix" });
  const second = split(p, "a", 49);
  Object.assign(p.scenes[0], { references: ["new"], first_frame: "f1", last_frame: null, source_image: "s1" });
  delete p.scenes[0].anchor;
  removeScene(p, "a");
  const left = p.scenes.find((s) => s.id === second.id);
  assert.deepEqual([left.references, left.first_frame, left.last_frame, left.source_image, "anchor" in left], [["new"], "f1", null, "s1", false]);
});

test("new guide frames are spread over the clip, stand in order of time and stop at the most a clip takes", () => {
  const one = withGuides([{ media: "a", at: 2.5, strength: 0.5 }], ["b", "c"], 6);
  assert.deepEqual(one, [{ media: "b", at: 2, strength: 1 }, { media: "a", at: 2.5, strength: 0.5 }, { media: "c", at: 4, strength: 1 }]);
  assert.equal(withGuides(one, Array.from({ length: 20 }, (_, i) => `x${i}`), 6).length, 8);
});

test("media gone from the bin leaves every place the model would be given it from", () => {
  const p = mk({ fixed_source_image: "x", fixed_references: { x: 1, k: 2 } });
  Object.assign(p.scenes[0], { source_image: "x", first_frame: "x", last_frame: "k", references: ["k", "x"] });
  Object.assign(p.scenes[1], { last_frame: "x", guide_frames: [{ media: "x", at: 1, strength: 1 }, { media: "k", at: 2, strength: 1 }] });
  assert.equal(dropMedia(p, (id) => id === "x"), true);
  assert.deepEqual([p.fixed_source_image, p.fixed_references], [null, { k: 2 }]);
  assert.deepEqual([p.scenes[0].source_image, p.scenes[0].first_frame, p.scenes[0].last_frame, p.scenes[0].references], ["", null, "k", ["k"]]);
  assert.equal(p.scenes[1].last_frame, null);
  assert.deepEqual(p.scenes[1].guide_frames.map((g) => g.media), ["k"]);
  assert.equal(dropMedia(p, (id) => id === "x"), false, "nothing left to drop");
});

test("what is set for all scenes is what a new scene starts with, wherever it is made", async () => {
  const { useForAll, referenceForAll, clearReferences } = await import("../edits.js");
  const { applyStory } = await import("../story.js");
  const p = mk();
  assert.deepEqual(useForAll(p, "first_frame", "x"), { on: true, n: 2, back: 0 });
  useForAll(p, "source_image", "y");
  referenceForAll(p, "r", { has: () => false, room: () => true });
  const sc = addScene(p);
  assert.deepEqual([sc.first_frame, sc.source_image, sc.references, sc.last_frame], ["x", "y", ["r"], undefined]);
  sc.references.push("z");
  assert.deepEqual(p.every_references, ["r"], "a scene's own list is its own");
  applyStory(p, ["A", "B", "", "new one"], undefined, []);
  const made = p.scenes.find((s) => s.text === "new one");
  assert.deepEqual([made.first_frame, made.source_image, made.references], ["x", "y", ["r"]]);
  dropMedia(p, (id) => id === "x" || id === "r");
  assert.deepEqual([p.fixed_first_frame, p.every_references, p.scenes[0].first_frame], [null, [], null]);
  referenceForAll(p, "q", { has: () => false, room: () => true });
  clearReferences(p);
  assert.deepEqual(addScene(p).references, undefined, "cleared: new scenes start with none");
  useForAll(p, "source_image", "y");
  assert.deepEqual([p.fixed_source_image, p.scenes[0].source_image], [null, ""]);
});

test("a split keeps the length of a clip made before the project's length was changed", () => {
  for (const frames of [72, 192]) {          // the project's length is now shorter, or longer, than the 5 s video
    const p = { num_frames_per_scene: frames, frame_rate: 24, scenes: [{ id: "a", text: "x", frames_mode: "project" }], scene_renders: { a: { media: { filename: "v.mp4" }, durationSec: 121 / 24, inSec: 0 } } };
    const second = split(p, "a", 97, { step: 8, base: 1 });
    assert.ok(second, "inside what is shown");
    const total = (p.scenes[0].frames + second.frames) / 24;
    assert.ok(Math.abs(total - 121 / 24) < 0.1, `5 s stay 5 s, got ${total}`);
  }
});

test("a picture taken off all scenes gives each scene back what it had, through a change of picture and a save", async () => {
  const { useForAll, referenceForAll } = await import("../edits.js");
  for (const key of ["first_frame", "last_frame", "source_image"]) {
    let p = { scenes: [{ id: "a", [key]: "own" }, { id: "b" }, { id: "c", [key]: "x" }] };
    useForAll(p, key, "x");
    p = JSON.parse(JSON.stringify(p));
    useForAll(p, key, "y");                                   // another one for all, before the first was taken off
    p.scenes[1][key] = "late";                                // picked by hand since
    p.scenes.push({ id: "d", [key]: "y" });                   // added since
    const r = useForAll(p, key, "y");
    assert.deepEqual([r.on, r.back, ...p.scenes.map((s) => s[key] || null)], [false, 2, "own", "late", "x", null], key);
  }
  const p = { scenes: [{ id: "a", references: ["r", "z"] }, { id: "b" }] };
  const on = { has: (s) => (s.references || []).includes("r"), room: () => true };
  referenceForAll(p, "r", on);
  assert.deepEqual(p.scenes.map((s) => s.references), [["r", "z"], ["r"]]);
  assert.equal(referenceForAll(p, "r", on).n, 1);
  assert.deepEqual(p.scenes.map((s) => s.references), [["r", "z"], []], "a scene's own pick stays");
});

test("a picture that left the media bin is not given back to a scene", async () => {
  const { useForAll } = await import("../edits.js");
  const p = { scenes: [{ id: "a", first_frame: "gone" }] };
  useForAll(p, "first_frame", "x");
  dropMedia(p, (id) => id === "gone");
  useForAll(p, "first_frame", "x");
  assert.equal(p.scenes[0].first_frame, null);
});

test("the half that is left of a split scene gets back what the scene had before a picture for all", () => {
  const p = { scenes: [{ id: "a", text: "x", first_frame: "own", references: ["R"], frames: 97 }, { id: "z", text: "y", references: [], frames: 97 }] };
  const every = { has: (s) => (s.references || []).includes("R"), room: () => true };
  useForAll(p, "first_frame", "all"); referenceForAll(p, "R", every);
  const half = split(p, "a", 49);
  removeScene(p, "a");
  useForAll(p, "first_frame", "all"); referenceForAll(p, "R", every);
  const left = p.scenes.find((s) => s.id === half.id);
  assert.deepEqual([left.first_frame, left.references, p.scenes.find((s) => s.id === "z").references], ["own", ["R"], []]);
});

test("what the timeline plays from the media bin and is not there is counted, each file once, and stays", () => {
  const p = { scenes: [{ id: "a", source: { type: "video", media_ref: "x" } }, { id: "b", source: { type: "video", media_ref: "x" } }, { id: "c", source: {} }],
    audio_tracks: [{ media_ref: "y" }, { pinned_bin_ref: "z" }, { media_ref: "here" }], overlay_tracks: [{ media_ref: "w" }, { kind: "text" }] };
  const before = JSON.stringify(p);
  assert.deepEqual(missingMedia(p, (id) => id !== "here"), { videos: 1, sounds: 2, pictures: 1 });
  assert.deepEqual(missingMedia(p, () => false), { videos: 0, sounds: 0, pictures: 0 });
  assert.equal(JSON.stringify(p), before);
});
