import test from "node:test";
import assert from "node:assert/strict";
import { applyAction, sheetOf } from "./window.js";

const make = () => {
  const project = { frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "a dog runs" }, { id: "b", text: "it stops" }] };
  return { project, edit: (fn) => fn(project) };
};

test("the sheet numbers the scenes from 1 with length and prompt", () => {
  const s = sheetOf(make().project);
  assert.match(s, /Scene 1 \(4\.04 s, no references\): a dog runs/);
  assert.match(s, /Scene 2/);
});

test("a length the Helper sets is one the model makes", () => {
  const p = make(), ps = { slots: () => [{ node: "FunUI Size", roles: [{ drives: "frames", input: "length", grid: [17, 5], fps: 24 }] }] };
  applyAction(p, { tool: "set_clip_length", args: { seconds: 4 } }, ps);
  assert.equal(p.project.num_frames_per_scene, 90);
  applyAction(p, { tool: "edit_scene", args: { scene: 1, seconds: 5 } }, ps);
  assert.equal(p.project.scenes[0].frames, 124);
});

test("allowed changes edit the prompt and length, add a scene after another, and set the default length", () => {
  const p = make();
  applyAction(p, { tool: "edit_scene", args: { scene: 2, text: "it sits", seconds: 8 } });
  assert.equal(p.project.scenes[1].text, "it sits");
  assert.equal(p.project.scenes[1].frames_mode, "custom");
  assert.ok(Math.abs(p.project.scenes[1].frames / 24 - 8) < 0.5);
  applyAction(p, { tool: "add_scene", args: { text: "a cat", after: 1 } });
  assert.deepEqual(p.project.scenes.map((s) => s.text), ["a dog runs", "a cat", "it sits"]);
  applyAction(p, { tool: "set_clip_length", args: { seconds: 6 } });
  assert.ok(Math.abs(p.project.num_frames_per_scene / 24 - 6) < 0.5);
  p.project.scenes[0].references = ["m1abcdef"]; p.project.scenes[0].source_image = "m2abcdef";
  assert.match(sheetOf(p.project), /Scene 1 .*references: m1abcdef.*aspect source: m2abcdef/);
  applyAction(p, { tool: "copy_reference", args: { scene: 3, from_scene: 1 } });
  assert.deepEqual(p.project.scenes[2].references, ["m1abcdef"]);
  assert.equal(p.project.scenes[2].source_image, "m2abcdef");
  assert.equal(applyAction(p, { tool: "edit_scene", args: { scene: 9, text: "x" } }), "no such scene");
});

import { catalogOf } from "./window.js";

test("the catalog lists the settings of the active modules with their value now, and set_setting writes through the pipeline", () => {
  const set = [];
  const ps = { activeModules: () => [{ id: "sampling_attention_bandit", title: "Attention explorer", settings: { enabled: { type: "bool", default: false, label: "Attention explorer" }, blocks: { type: "string", default: "2-10" } } }],
    currentValues: () => ({ sampling_attention_bandit: { enabled: true } }), modulesById: () => ({ sampling_attention_bandit: { settings: { blocks: { type: "string" } } } }),
    setModuleValue: (...a) => set.push(a) };
  const cat = catalogOf(ps);
  assert.deepEqual(cat.map((x) => [x.name, x.now]), [["enabled", true], ["blocks", "2-10"]]);
  applyAction({ project: { scenes: [] } }, { tool: "set_setting", args: { module: "sampling_attention_bandit", setting: "blocks", value: "2-10,29-90" } }, ps);
  assert.deepEqual(set, [["sampling_attention_bandit", "blocks", "2-10,29-90"]]);
});

test("prefix, postfix, variables and shortcuts: the sheet shows them and allowed changes reach the project and the library", async () => {
  const calls = [];
  const project = { anchor: "film still", postfix: "", negative: "", variables: [{ name: "dog", value: "a collie" }], scenes: [] };
  const p = { project, setAnchor: (v) => { project.anchor = v; }, setPostfix: (v) => { project.postfix = v; }, setPostfixEnabled: (v) => { project.postfix_enabled = v; }, setNegative: (v) => { project.negative = v; }, setField: (k, v) => { project[k] = v; } };
  const api = { saveShortcut: async (...a) => { calls.push(["save", ...a]); }, deleteShortcut: async (n) => { calls.push(["delete", n]); } };
  assert.match(sheetOf(project), /scene prompt\): film still[\s\S]*\$dog = a collie/);
  applyAction(p, { tool: "set_project_text", args: { field: "anchor", text: "cinema" } });
  applyAction(p, { tool: "set_variable", args: { name: "cat", value: "a tabby" } });
  applyAction(p, { tool: "set_variable", args: { name: "dog", value: "a pug" } });
  applyAction(p, { tool: "remove_variable", args: { name: "cat" } });
  assert.equal(project.anchor, "cinema");
  assert.deepEqual(project.variables, [{ name: "dog", value: "a pug" }]);
  await applyAction(p, { tool: "save_shortcut", args: { name: "sunset", triggers: ["sunset"], replacements: ["golden light"], existing: true } }, null, api);
  await applyAction(p, { tool: "remove_shortcut", args: { name: "old" } }, null, api);
  assert.deepEqual(calls, [["save", { name: "sunset", triggers: ["sunset"], replacements: ["golden light"], enabled: true, category: "", sub_category: "" }, "sunset"], ["delete", "old"]]);
});

import { inputsOf } from "./window.js";

test("pipeline inputs are listed with their choices, set together in one save", async () => {
  const saved = [], restored = [], prefs = {};
  const ps = { slots: () => [{ id: "s1", node: "FunUISampler", group: "Sampling", inputs: { steps: 20, model: ["x", 0] } }],
    save: async (b) => { saved.push(b); }, restore: async (b) => { restored.push(b); return { refused: [] }; } };
  const app = { pipeline: ps, api: { describeNodes: async () => ({ nodes: { FunUISampler: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100, default: 20 }, { name: "sampler_name", type: "COMBO", choices: ["euler", "seeds_2"], default: "euler" }, { name: "model", type: "COMBO", choices: ["a"] }] } } }) } };
  const list = await inputsOf(app);
  assert.deepEqual(list.map((x) => [x.slot, x.name, x.now]), [["s1", "steps", 20], ["s1", "sampler_name", "euler"]]);       // a wired input is not a value
  const p = { project: { scenes: [] }, setPref: (k, v) => { prefs[k] = v; }, setField: (k, v) => { prefs[k] = v; } };
  await applyAction(p, { tool: "set_node_inputs", args: { changes: [{ slot: "s1", input: "steps", value: 5 }, { slot: "s1", input: "sampler_name", value: "seeds_2" }] } }, ps);
  assert.deepEqual(saved, [{ inputs: { s1: { steps: 5, sampler_name: "seeds_2" } } }]);
});

test("cuts: the sheet says which scenes are one clip, cut_scene splits a scene, set_cut_words saves the words", async () => {
  const saved = [];
  const project = { frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "a dog runs" }, { id: "b", text: "" }] };
  const p = { project, edit: (fn) => fn(project) };
  assert.match(sheetOf(project), /Scene 1 /);
  applyAction(p, { tool: "cut_scene", args: { scene: 1 } });
  assert.equal(project.scenes.length, 3);
  assert.match(sheetOf(project), /Scene 1 .*one clip with scenes 1 and 2/);
  await applyAction(p, { tool: "set_cut_words", args: { words: ["qcut", "scene"] } }, null, { saveStoryMarkers: async (w) => { saved.push(w); } });
  assert.deepEqual(saved, [["qcut", "scene"]]);
});

test("the postfix switch is changed through the same tool", () => {
  const project = { scenes: [], postfix_enabled: true };
  applyAction({ project, setPostfixEnabled: (v) => { project.postfix_enabled = v; } }, { tool: "set_project_text", args: { field: "postfix_enabled", text: false } });
  assert.equal(project.postfix_enabled, false);
});

test("set_story splits the new text at the cut word and rewrites the scenes in order", async () => {
  const project = { frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "one", source: { type: "carry" } }, { id: "b", text: "two", source: { type: "carry" } }] };
  const p = { project, edit: (fn) => fn(project) };
  const api = { storySplit: async (text) => ({ scenes: text.split("\nqcut\n") }) };
  const out = await applyAction(p, { tool: "set_story", args: { text: "uno\nqcut\ndos\nqcut\ntres" } }, null, api);
  assert.match(out, /3 scenes/);
  assert.deepEqual(project.scenes.map((s) => s.text), ["uno", "dos", "tres"]);
});

test("run_action picks the named scenes, starts the app's action without waiting, and refuses one that is not offered", async () => {
  const picked = [], ran = [];
  const project = { scenes: [{ id: "a" }, { id: "b" }, { id: "c" }] };
  const app = { selection: { pick: (id, o) => picked.push([id, Boolean(o.additive)]) }, actions: [{ id: "generate-selected", label: "Generate selected", run: () => { ran.push("go"); } }, { id: "hidden", label: "Hidden", when: () => false, run: () => ran.push("no") }] };
  const out = applyAction({ project }, { tool: "run_action", args: { action: "generate-selected", scenes: [2, 3] } }, null, null, app);
  assert.equal(out, "Started: Generate selected");
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(picked, [["b", false], ["c", true]]);
  assert.deepEqual(ran, ["go"]);
  assert.equal(applyAction({ project }, { tool: "run_action", args: { action: "hidden" } }, null, null, app), "that action is not available now");
});

test("a scene can get its own prefix and go back to the project's", () => {
  const p = make();
  applyAction(p, { tool: "edit_scene", args: { scene: 2, prefix: " warm light " } });
  assert.equal(p.project.scenes[1].anchor, "warm light");
  assert.match(sheetOf(p.project), /Scene 2 .*own prefix: warm light/);
  applyAction(p, { tool: "edit_scene", args: { scene: 2, prefix: "" } });
  assert.equal(p.project.scenes[1].anchor, "");                       // no prefix at all for this scene
  applyAction(p, { tool: "edit_scene", args: { scene: 2, project_prefix: true } });
  assert.equal("anchor" in p.project.scenes[1], false);
});

test("pinned references show in the sheet, share_reference gives every scene the same ones, copy_reference picks the scene so the media bin shows it", () => {
  const picked = [];
  const project = { frame_rate: 24, num_frames_per_scene: 97, fixed_references: { pin1: 1 }, scenes: [{ id: "a", text: "x", references: ["r1", "r2"] }, { id: "b", text: "y" }, { id: "c", text: "z", references: ["r1"] }] };
  const p = { project, edit: (fn) => fn(project) };
  assert.match(sheetOf(project), /Scene 2 .*references: pin1 \(pinned to every scene\)/);
  const out = applyAction(p, { tool: "share_reference", args: { from_scene: 1 } });
  assert.match(out, /2 scenes got the references of scene 1/);
  assert.deepEqual(project.scenes[1].references, ["r1", "r2"]);
  assert.deepEqual(project.scenes[2].references, ["r1", "r2"]);
  applyAction(p, { tool: "copy_reference", args: { scene: 2, from_scene: 3 } }, null, null, { selection: { pick: (id) => picked.push(id) } });
  assert.deepEqual(picked, ["b"]);
});

test("the helper reads which picture a scene starts with and ends on", () => {
  assert.match(sheetOf({ id: "P", scenes: [{ id: "a", text: "x", first_frame: "f1abcdef", last_frame: "l1abcdef" }] }), /first frame: f1abcdef, last frame: l1abcdef/);
});

test("a scene the helper adds gets the first scene's references and aspect source", () => {
  const p = make();
  p.project.scenes[0].references = ["m1abcdef", "m3abcdef"]; p.project.scenes[0].source_image = "m2abcdef";
  applyAction(p, { tool: "add_scene", args: { text: "a cat" } });
  const added = p.project.scenes[p.project.scenes.length - 1];
  assert.deepEqual(added.references, ["m1abcdef", "m3abcdef"]);
  assert.equal(added.source_image, "m2abcdef");
  added.references.push("x");
  assert.deepEqual(p.project.scenes[0].references, ["m1abcdef", "m3abcdef"]);       // a copy, not the same list
});

test("a batch of shortcut changes renames, edits and deletes in order and keeps what it did not name", async () => {
  const calls = [];
  const api = { shortcuts: async () => ({ shortcuts: [{ name: "a", triggers: ["aa"], replacements: ["one"], enabled: false, category: "k", sub_category: "s" }] }),
    saveShortcut: async (...x) => { calls.push(["save", ...x]); }, deleteShortcut: async (n) => { calls.push(["delete", n]); } };
  const said = await applyAction({ project: { scenes: [] } }, { tool: "edit_shortcuts", args: { changes: [{ name: "a", new_name: "alpha" }, { name: "c", delete: true }] } }, null, api);
  assert.equal(said, "Changed 2 shortcuts");
  assert.deepEqual(calls, [["save", { name: "alpha", triggers: ["aa"], replacements: ["one"], enabled: false, category: "k", sub_category: "s" }, "a"], ["delete", "c"]]);
});

test("a batch makes every change of its list, and says how many failed", async () => {
  const p = make();
  const done = await applyAction(p, { tool: "change_many", args: { changes: [{ tool: "edit_scene", args: { scene: 1, text: "a cat" } }, { tool: "edit_scene", args: { scene: 2, text: "a bird" } }] } });
  assert.equal(done, "2 changes made");
  assert.deepEqual(p.project.scenes.map((s) => s.text), ["a cat", "a bird"]);
  const part = await applyAction(p, { tool: "change_many", args: { changes: [{ tool: "edit_scene", args: { scene: 1, text: "x" } }, { tool: "edit_scene", args: { scene: 7, text: "y" } }] } });
  assert.match(part, /^changed 1 of 2: no such scene/);
});

import { aboutAction } from "./window.js";

const story = (words) => ({ storyMarkers: async () => ({ markers: words }), storySplit: async (text) => ({ scenes: text.split(/\s*\nqcut\n\s*/) }) });
const three = () => {
  const project = { frame_rate: 24, num_frames_per_scene: 97, scenes: ["one fox", "two owls", "three deer"].map((text, i) => ({ id: "abc"[i], text, source: { type: "carry" } })), scene_renders: { b: { media: {} } } };
  return { project, edit: (fn) => fn(project) };
};

test("a story without cut words goes into the first scene and leaves the others, and the card says so", async () => {
  const p = three(), ev = { tool: "set_story", args: { text: "a new line" } };
  assert.match((await aboutAction(p, ev, story([])))[0], /There are no cut words/);
  await applyAction(p, ev, null, story([]));
  assert.deepEqual(p.project.scenes.map((s) => s.text), ["a new line", "two owls", "three deer"]);
});

test("the card of a story that is shorter names the scenes that go, and the project is not touched by asking", async () => {
  const p = three(), about = await aboutAction(p, { tool: "set_story", args: { text: "one fox\nqcut\nthree deer" } }, story(["qcut"]));
  assert.equal(about.length, 1);
  assert.match(about[0], /^This removes 1 scene, with the video already made: two owls$/);
  assert.equal(p.project.scenes.length, 3);
  assert.deepEqual(await aboutAction(p, { tool: "set_story", args: { text: "a\nqcut\nb\nqcut\nc" } }, story(["qcut"])), []);
});

test("the card of a prompt change shows the prompt as it is", async () => {
  assert.deepEqual(await aboutAction(three(), { tool: "edit_scene", args: { scene: 2, text: "x" } }), ["The prompt of scene 2 now: two owls"]);
});

test("a scene number means the scene the model was told about, also after the person moved or removed scenes", async () => {
  const p = three(), known = ["a", "b", "c"];
  p.project.scenes.reverse();
  applyAction(p, { tool: "edit_scene", args: { scene: 1, text: "still the first" } }, null, null, null, known);
  assert.equal(p.project.scenes.find((s) => s.id === "a").text, "still the first");
  assert.match((await aboutAction(p, { tool: "edit_scene", args: { scene: 1, text: "x" } }, null, known))[0], /this is scene 3 now/);
  p.project.scenes = p.project.scenes.filter((s) => s.id !== "b");
  assert.equal(applyAction(p, { tool: "edit_scene", args: { scene: 2, text: "x" } }, null, null, null, known), "no such scene");
});

test("a scene added on a timeline ordered by hand plays after the scene it was added after", () => {
  const p = three();
  Object.assign(p.project, { timeline_manually_ordered: true, timeline_order: ["c", "a", "b"] });
  applyAction(p, { tool: "add_scene", args: { text: "new", after: 3 } });
  const made = p.project.scenes.find((s) => s.text === "new").id;
  assert.deepEqual(p.project.timeline_order, ["c", "a", "b", made], "scene 3 is the third on the timeline");
});

test("on a timeline ordered by hand the scenes are numbered as they play", () => {
  const p = three();
  Object.assign(p.project, { timeline_manually_ordered: true, timeline_order: ["c", "a", "b"] });
  assert.equal(applyAction(p, { tool: "edit_scene", args: { scene: 1, text: "first of all" } }), "Scene 1 changed");
  assert.equal(p.project.scenes.find((s) => s.id === "c").text, "first of all");
  assert.match(sheetOf(p.project), /Scene 1 \([^)]*\): first of all/);
});

test("a video clip is told as one with its own length, and is not changed as if it had a prompt", () => {
  const p = three();
  p.project.scenes[1] = { id: "b", source: { type: "video" }, source_dur: 3.5 };
  assert.match(sheetOf(p.project), /Scene 2 \(3\.50 s\): a video clip/);
  assert.match(applyAction(p, { tool: "edit_scene", args: { scene: 2, seconds: 9 } }), /^not changed: scene 2 is a video clip/);
  assert.equal(p.project.scenes[1].frames_mode, undefined);
});

test("saving over a shortcut keeps where it stands in the library and that it is off", async () => {
  const saved = [], api = { shortcuts: async () => ({ shortcuts: [{ name: "sunset", triggers: ["s"], replacements: ["old"], enabled: false, category: "Light", sub_category: "Evening" }] }), saveShortcut: async (...x) => { saved.push(x); } };
  await applyAction({ project: { scenes: [] } }, { tool: "save_shortcut", args: { name: "sunset", triggers: ["s"], replacements: ["new"], existing: true } }, null, api);
  assert.deepEqual(saved[0], [{ name: "sunset", triggers: ["s"], replacements: ["new"], enabled: false, category: "Light", sub_category: "Evening" }, "sunset"]);
  await applyAction({ project: { scenes: [] } }, { tool: "save_shortcut", args: { name: "dawn", triggers: ["d"], replacements: ["x"], existing: false } }, null, api);
  assert.deepEqual(saved[1], [{ name: "dawn", triggers: ["d"], replacements: ["x"], enabled: true, category: "", sub_category: "" }, undefined]);
});

test("the helper is told when the model in use reads no negative prompt", () => {
  const project = { negative: "rain", scenes: [] };
  assert.match(sheetOf(project), /Negative prompt: rain/);
  assert.match(sheetOf(project, false), /Negative prompt: \(the model in use does not read one\)/);
});
