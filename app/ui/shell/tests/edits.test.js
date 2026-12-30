import test from "node:test";
import assert from "node:assert/strict";
import { addScene, duplicateScene, removeScene, dropMedia, withGuides, missingMedia, useForAll, referenceForAll } from "../edits.js";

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

test("removing a scene takes its plan and current render, and leaves the video it made and its takes with their rating", () => {
  const media = { filename: "x.mp4" }, clip = { id: "v1", scene_id: "b", media, start_sec: 4, dur_sec: 4, in_sec: 0 };
  const p = mk({ scene_renders: { b: { media, promptId: "p" } }, scene_variants: { b: [{ media, promptId: "p", rating: "" }] }, video_clips: [{ ...clip }] });
  Object.assign(p.scenes[1], { rating: "9", rated: { at: 3 } });
  assert.equal(removeScene(p, "b"), true);
  assert.deepEqual([p.scenes.map((x) => x.id), p.scene_renders, p.video_clips], [["a"], {}, [clip]]);
  assert.deepEqual([p.scene_variants.b[0].rating, p.scene_variants.b[0].rated], ["9", { at: 3 }]);
  assert.equal(removeScene(p, "b"), false);
});

test("clearReferences empties every scene's own list, keeps the pins, and says how many pictures were in use", async () => {
  const { clearReferences, allReferences } = await import("../edits.js");
  const p = { fixed_references: { a: 1 }, scenes: [{ id: "x", references: ["b", "c"] }, { id: "y", references: ["b"] }, { id: "z" }] };
  assert.equal(allReferences(p).size, 2);
  assert.equal(clearReferences(p), 2);
  assert.deepEqual([p.scenes.map((s) => s.references || []), p.fixed_references, clearReferences(p)], [[[], [], []], { a: 1 }, 0]);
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

test("what the timeline plays from the media bin and is not there is counted, each file once, and stays", () => {
  const p = { scenes: [{ id: "c", source: {} }], video_clips: [{ id: "v1", media_ref: "x" }, { id: "v2", media_ref: "x" }, { id: "v3", media: { filename: "r.mp4" } }],
    audio_tracks: [{ media_ref: "y" }, { pinned_bin_ref: "z" }, { media_ref: "here" }], overlay_tracks: [{ media_ref: "w" }, { kind: "text" }] };
  const before = JSON.stringify(p);
  assert.deepEqual(missingMedia(p, (id) => id !== "here"), { videos: 1, sounds: 2, pictures: 1 });
  assert.deepEqual(missingMedia(p, () => false), { videos: 0, sounds: 0, pictures: 0 });
  assert.equal(JSON.stringify(p), before);
});

test("a copy of a scene goes on the end with everything it asks for, without its rating and takes", () => {
  const p = mk({ scene_renders: { a: { media: { filename: "x.mp4" } } }, scene_variants: { a: [{ media: { filename: "x.mp4" } }] }, before_all: { first_frame: { a: "old" }, references: { r1: ["a"], r2: ["b"] } } });
  Object.assign(p.scenes[0], { rating: "9", rated: { at: 3 }, references: ["r1"], guide_frames: [{ media: "g", at: 1, strength: 1 }] });
  const sc = duplicateScene(p, "a");
  assert.deepEqual([p.scenes.map((s) => s.text), sc.rating, sc.rated, sc.references, sc.source], [["A", "B", "A"], "", {}, ["r1"], { type: "empty" }]);
  assert.ok(sc.id !== "a" && !(sc.id in p.scene_renders) && !(sc.id in p.scene_variants));
  assert.deepEqual(p.before_all, { first_frame: { a: "old", [sc.id]: "old" }, references: { r1: ["a", sc.id], r2: ["b"] } });
  sc.guide_frames[0].at = 5;
  assert.equal(p.scenes[0].guide_frames[0].at, 1);
  assert.equal(duplicateScene(p, "nobody"), null);
});
