import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { createDom } from "../../shell/dom.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(async () => { (await import("../../composer/elements/notice.js"))._resetNotices(); teardownDom(); });

const rig = (phase, extra = {}, api = {}) => {
  const handlers = {};
  const doc = { id: "P", num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a", text: "x" }] };
  const g = { DONE: "done", FAILED: "failed", CANCELLED: "cancelled", run: { state: { phase, images: [{ filename: "a.mp4" }] } },
    state() { return this.run.state; }, on: (k, fn) => { handlers[k] = fn; }, subscribe: () => () => {}, cancel() {},
    waitForTerminal: () => Object.assign(Promise.resolve("done"), { cancel() {} }), ...extra };
  const project = { project: doc, get scenes() { return doc.scenes; }, selected: null,
    edit: (fn) => fn(doc), addMade: (fn) => fn(doc), addMadeTo: async (_id, fn) => fn(doc), pref: (k, d) => ((doc.editor_settings || {})[k] ?? d) };
  const app = { dom: createDom(), project, selection: { ids: [], pick(id) { this.ids = [id]; } }, lastRun: { n: 0 }, runner: {}, pipeline: { slots: () => [{ id: "s", roles: [{ at: "generation.seed", input: "seed" }], inputs: {} }] }, generate: g, api: { newTasteGeneration: () => Promise.resolve({}), ...api }, on: () => () => {} };
  const host = document.createElement("div");
  hub.setup({ host, app });
  return { handlers, doc, host, app };
};

test("a run that finished before the page reloaded lands on Video 1", async () => {
  const { handlers, doc } = rig("done");
  handlers.adopt({ sceneId: "a", projectId: "P" });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(doc.scene_renders.a.media.filename, "a.mp4");
  assert.deepEqual(doc.video_clips.map((k) => [k.scene_id, k.media.filename, k.start_sec, k.dur_sec]), [["a", "a.mp4", 0, 3.88]]);
});

test("a training preview found after a reload is put on no clip", async () => {
  for (const phase of ["done", "running"]) {
    const { handlers, doc } = rig(phase);
    doc.scene_renders = { a: { media: { filename: "liked.mp4" } } };
    handlers.adopt({ sceneId: "a", projectId: "P", made: { preview: true } });
    await new Promise((r) => setTimeout(r, 0));
    assert.deepEqual([doc.scene_renders.a.media.filename, doc.scene_variants], ["liked.mp4", undefined]);
  }
});

test("a run from before the reload goes to its own project while another one is open", async () => {
  let look = null;
  const { handlers, app } = rig("running", { subscribe: (fn) => { look = fn; return () => {}; } });
  const other = { id: "Q", frame_rate: 25, scenes: [{ id: "z", text: "y" }] };
  const asked = [];
  app.project.addMadeTo = async (id, fn) => { asked.push(id); return fn(other); };
  handlers.adopt({ sceneId: "z", projectId: "Q" });
  assert.deepEqual(asked, []);
  app.generate.run.state.phase = "done";
  look(app.generate.run.state);
  look(app.generate.run.state);
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(asked, ["Q"]);
  assert.equal(other.scene_renders.z.media.filename, "a.mp4");
});

test("a queue the backend refuses is said in the refusal's own words, not thrown", async () => {
  const { host } = rig("idle", { generate: async () => false, run: { state: { phase: "idle", images: [], error: { message: "node 7 refused the graph" } } } });
  host.querySelector("button").click();           // ▶ Generate
  await new Promise((r) => setTimeout(r, 20));
  assert.match(document.body.textContent, /node 7 refused the graph/);
});

test("a batch of takes runs the unit N times, keeps every render as a take, and starts one taste generation for all of them", async () => {
  let queued = 0, fresh = 0, n = 0;
  const { app, doc } = rig("idle", { generate: async () => { queued += 1; return true; }, waitForTerminal: () => Object.assign(Promise.resolve("done"), { cancel() {} }) });
  app.api.newTasteGeneration = () => { fresh += 1; return Promise.resolve({}); };
  const g = app.generate;
  Object.defineProperty(g.run.state, "images", { get: () => [{ filename: `t${++n}.mp4` }] });
  g.run.state.promptId = "p";
  await app.runner.units(["a"], 3);
  assert.equal(queued, 3);
  assert.equal(fresh, 1, "all takes stay pending for a rating");
  assert.deepEqual(doc.scene_variants.a.map((t) => t.media.filename), ["t1.mp4", "t2.mp4", "t3.mp4"]);
  assert.equal(doc.scene_renders.a.media.filename, "t3.mp4");
});

test("the take that was on the clip keeps its rating when a newer one replaces it; only the last twenty-four are kept", async () => {
  const { app, doc } = rig("idle", { generate: async () => true });
  doc.scenes[0].rating = "10";
  doc.scene_renders = { a: { media: { filename: "old.mp4" }, promptId: "p0" } };
  doc.scene_variants = { a: [{ media: { filename: "old.mp4" }, promptId: "p0", rating: "" }] };
  app.generate.run.state.promptId = "p1";
  await app.runner.units(["a"], 1);
  assert.equal(doc.scene_variants.a[0].rating, "10");
  doc.scene_variants.a = Array.from({ length: 30 }, (_, i) => ({ media: { filename: `${i}.mp4` }, promptId: `q${i}`, rating: "" }));
  await app.runner.units(["a"], 1);
  assert.equal(doc.scene_variants.a.length, 24);
});

test("a render from before takes becomes a take; the oldest unrated take goes first when the cap is hit, never a rated one", async () => {
  const { app, doc } = rig("idle", { generate: async () => true });
  doc.scenes[0].rating = "10";
  doc.scene_renders = { a: { media: { filename: "legacy.mp4" } } };
  app.generate.run.state.promptId = "p1";
  await app.runner.units(["a"], 1);
  assert.deepEqual(doc.scene_variants.a.map((t) => [t.media.filename, t.rating]), [["legacy.mp4", "10"], ["a.mp4", ""]]);
  doc.scene_variants.a = Array.from({ length: 24 }, (_, i) => ({ media: { filename: `${i}.mp4` }, promptId: `q${i}`, rating: i === 0 ? "10" : "" }));
  await app.runner.units(["a"], 1);
  assert.equal(doc.scene_variants.a[0].media.filename, "0.mp4", "the rated one stays");
  assert.ok(!doc.scene_variants.a.some((t) => t.media.filename === "1.mp4"), "the oldest unrated went");
});

test("a batch with no seed input says so and makes nothing", async () => {
  let queued = 0;
  const { app } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.pipeline.slots = () => [];
  await app.runner.units(["a"], 3);
  assert.equal(queued, 0);
  assert.match(document.body.textContent, /no seed input/);
});

test("Generate refuses, saying why, while the open project's pipeline is not the live one", async () => {
  let queued = 0;
  const { host, app } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.pipelineOwned = () => false;
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(queued, 0);
  assert.match(document.body.textContent, /Not started: this project.s pipeline is not loaded yet/);
});

test("a run uses the pipeline as it was at the click, whatever is edited while its shots are made", async () => {
  const sent = [];
  const { app, doc } = rig("idle", { generate: async (a) => { sent.push(a.slots); app.pipeline.slots = () => [{ id: "s", roles: [], inputs: { steps: 99 } }]; return true; } });
  doc.scenes.push({ id: "c", text: "y" });
  app.pipeline.slots = () => [{ id: "s", roles: [{ at: "generation.seed", input: "seed" }], inputs: { steps: 20 } }];
  await app.runner.units(["a", "c"]);
  assert.equal(sent.length, 2);
  assert.ok(sent.every((s) => s[0].inputs.steps === 20));
});

test("a scene edited while an earlier shot of the run is making goes as it read at the click; the run's own render still reaches the next shot", async () => {
  const seen = [];
  let calls = 0;
  const { app, doc } = rig("idle", { generate: async () => { calls += 1; if (calls === 1) doc.scenes.find((s) => s.id === "c").text = "edited"; return true; } });
  doc.scenes.push({ id: "c", text: "at click" });
  app.inputHooks = [async ({ project, scene }) => { seen.push([scene.text, Boolean((project.scene_renders || {}).a)]); return {}; }];
  await app.runner.units(["a", "c"]);
  assert.deepEqual(seen, [["x", false], ["at click", true]]);
});

test("Generate this scene clicked while a run is going says so, and queues nothing more", async () => {
  let queued = 0, finish;
  const { app, doc, host } = rig("idle", { generate: async () => { queued += 1; return true; }, waitForTerminal: () => Object.assign(new Promise((r) => { finish = r; }), { cancel() {} }) });
  let heard;
  app.on = (fn) => { heard = fn; return () => {}; };
  host.remove();
  const h2 = document.createElement("div");
  hub.setup({ host: h2, app });
  app.project.selected = doc.scenes[0];
  const before = document.body.textContent;
  app.runner.units(["a"]);
  await new Promise((r) => setTimeout(r, 0));
  heard("generate.scene");
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(queued, 1);
  assert.match(document.body.textContent.replace(before, ""), /already going/);
  finish("cancelled");
});

test("an edit still on its way when Generate is clicked (the Story box splitting) lands before the run reads the project", async () => {
  const seen = [];
  const { app, doc } = rig("idle", { generate: async () => true });
  app.beforeRun = [async () => { await new Promise((r) => setTimeout(r, 10)); doc.scenes[0].text = "typed last"; }];
  app.inputHooks = [({ scene }) => { seen.push(scene.text); return {}; }];
  await app.runner.units(["a"]);
  assert.deepEqual(seen, ["typed last"]);
});

test("a run that fails while running says which module and the backend's own reason", async () => {
  const { app } = rig("idle", { generate: async () => true, waitForTerminal: () => Object.assign(Promise.resolve("failed"), { cancel() {} }) });
  app.generate.run.state.error = { module: "two_stage", message: "Saving image outside the output folder is not allowed." };
  await app.runner.units(["a"]);
  const note = () => document.querySelector(".cx-notice-danger");
  assert.match(note().textContent, /^Scene 1: generation failed in two_stageSaving image outside the output folder/);
  await new Promise((r) => setTimeout(r, 3400));
  assert.ok(note(), "it stays when the short notes have gone");
  app.generate.run.state.error = null;
  app.generate.waitForTerminal = () => Object.assign(Promise.resolve("cancelled"), { cancel() {} });
  await app.runner.units(["a"]);
  assert.equal(note(), null, "the next run takes it away");
});

test("a streamed run that fails late puts the finished part on the scene, and a part that sits out from now on is named", async () => {
  const { app, doc } = rig("idle", { generate: async () => true, waitForTerminal: () => Object.assign(Promise.resolve("failed"), { cancel() {} }) });
  app.generate.run.state.error = { module: "two_stage", held: true, message: "KeyError" };
  app.generate.run.state.images = [{ filename: "part.mp4" }];
  const before = document.body.textContent;
  await app.runner.units(["a"]);
  const said = document.body.textContent.replace(before, "");
  assert.equal(doc.scene_renders.a.media.filename, "part.mp4");
  assert.match(said, /finished before the failure is on the scene/);
  assert.match(said, /two_stage sits out from now on/);
});

test("a streamed run from before the reload that failed still brings its finished part", async () => {
  const { handlers, doc } = rig("failed");
  handlers.adopt({ sceneId: "a", projectId: "P" });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(doc.scene_renders.a.media.filename, "a.mp4");
});

test("a project that already has a run in the backend's queue (another tab) is not queued again, and the click says why", async () => {
  let queued = 0;
  const { app } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.api.projectQueued = async (id) => id === "P";
  const before = document.body.textContent;
  await app.runner.units(["a"]);
  assert.equal(queued, 0);
  assert.match(document.body.textContent.replace(before, ""), /already has a run in the backend's queue/);
});

test("another tab's run that starts between this run's shots stops this run before its next shot", async () => {
  let queued = 0, asks = 0;
  const { app, doc } = rig("idle", { generate: async () => { queued += 1; return true; } });
  doc.scenes.push({ id: "c", text: "y" });
  app.api.projectQueued = async () => ++asks > 1;
  await app.runner.units(["a", "c"]);
  assert.equal(queued, 1);
});

test("a refusal said while a shot is being queued names the scene", async () => {
  const handlers = {};
  const { app, doc } = rig("idle", { on: (k, fn) => { handlers[k] = fn; }, generate: async () => { handlers.say("Length is 5000, above the largest 4096 it takes"); return false; } });
  doc.scenes.push({ id: "c", text: "y" });
  const before = document.body.textContent;
  await app.runner.units(["c"]);
  assert.match(document.body.textContent.replace(before, ""), /Scene 2 was not startedLength is 5000/, "in the card that stays until it is closed");
});

test("a scene removed while it was being made: the result is not dropped in silence, it says where the file is", async () => {
  const { app, doc } = rig("idle", { generate: async () => { doc.scenes.splice(0, 2); return true; } });
  app.project.addMadeTo = async (_id, fn) => fn(doc);
  const before = document.body.textContent;
  await app.runner.units(["a"]);
  assert.match(document.body.textContent.replace(before, ""), /was removed while it was being made.*Undo.*Generated & Output Files/);
});

test("a picture no longer in the media bin is dropped from the scene before the run, and said, instead of failing in the backend", async () => {
  const { app, doc } = rig("idle", { generate: async () => true });
  doc.scenes[0].references = ["deadbeef0000", "aaaaaaaaaaaa"];
  doc.scenes[0].source_image = "deadbeef0001";
  app.api.media = async () => ({ media: [{ id: "aaaaaaaaaaaa" }] });
  await app.runner.units(["a"], 1);
  assert.deepEqual(doc.scenes[0].references, ["aaaaaaaaaaaa"]);
  assert.equal(doc.scenes[0].source_image, "");
  assert.match(document.body.textContent, /no longer in the media bin/);
});

test("with New seed every Generate off, the seed node's own number runs, and the seed used is kept for the Sampler window", async () => {
  const sent = [];
  const { app, doc } = rig("idle", { generate: async ({ inputs }) => { sent.push(inputs); return true; } });
  app.pipeline.slots = () => [{ id: "s", roles: [{ at: "generation.seed", input: "seed" }], inputs: { seed: 42 } }];
  doc.editor_settings = { random_seed: false };
  await app.runner.units(["a"], 1);
  assert.equal((sent[0].s || {}).seed, undefined, "nothing overrides the node's 42");
  assert.equal(app.lastRun.seed, 42);
  doc.editor_settings = {};
  await app.runner.units(["a"], 1);
  assert.notEqual(sent[1].s.seed, undefined, "the default draws a fresh one");
});

test("Quick A/B runs the picked scene with every enhancement off and the seed its clip was made with; the next Generate has them again", async () => {
  const sent = [];
  const { app, doc } = rig("idle", { generate: async ({ inputs, slots }) => { sent.push({ inputs, off: slots[0].off }); return true; } });
  app.pipeline.plainRun = (slots) => slots.map((s) => ({ ...s, off: true }));
  app.selection.ids = ["a"];
  await app.runner.quickAB();
  assert.equal(sent.length, 0, "no earlier run, nothing to compare with");
  assert.match(document.body.textContent, /generate the scene once first/);
  app.lastRun.seed = 99;                                      // another scene ran after this one
  doc.scene_renders = { a: { media: { filename: "old.mp4" }, promptId: "p0", seed: 1234 } };
  doc.editor_settings = {};                                   // the default: a fresh seed every Generate, which Quick A/B must override
  await app.runner.quickAB();
  assert.equal(sent.length, 1);
  assert.equal(sent[0].off, true, "enhancements are off in what the run gets");
  assert.equal(sent[0].inputs.s.seed, 1234);
  assert.equal(app.lastRun.seed, 1234);
  await app.runner.units(["a"], 1);
  assert.notEqual(sent[1].inputs.s.seed, 1234, "the next ordinary Generate is fresh again");
  assert.equal(sent[1].off, undefined);
});

test("Quick A/B compares with the clip as the model made it, and says so; without that one it says what was done to the clip", async () => {
  const { app, doc } = rig("idle", { generate: async () => { doc.scene_renders = { a: { media: { filename: "new.mp4", type: "output" }, promptId: "p1", seed: 5 } }; return true; } });
  app.pipeline.plainRun = (slots) => slots;
  app.selection.ids = ["a"];
  const larger = { filename: "old_up.mp4", subfolder: "funui_upscaled", type: "output" };
  const shown = () => [...document.querySelectorAll("video")].map((v) => v.src || v.getAttribute("src") || "").join(" ");
  const close = () => document.querySelectorAll(".cx-modal").forEach((n) => [...n.querySelectorAll("button")].find((b) => /Close/.test(b.getAttribute("aria-label") || b.textContent)).click());
  doc.scene_renders = { a: { media: larger, promptId: "p0", seed: 5 } };
  doc.scene_variants = { a: [{ media: { filename: "old_raw.mp4", type: "output" }, promptId: "p0" }, { media: larger, promptId: "p0" }] };
  await app.runner.quickAB();
  assert.match(document.body.textContent, /as the model made them/);
  assert.match(shown(), /old_raw/);
  close();
  await new Promise((r) => setTimeout(r, 400));
  doc.scene_renders = { a: { media: larger, promptId: "p0", seed: 5 } };
  doc.scene_variants = { a: [{ media: larger, promptId: "p0" }] };
  await app.runner.quickAB();
  assert.match(document.body.textContent, /was upscaled or interpolated afterwards and the new one was not/);
  close();
});

test("Quick A/B sends the words its clip was made with, not a new draw; a text changed since is expanded anew", async () => {
  const sent = [];
  const { app, doc } = rig("idle", { generate: async ({ inputs, made }) => { sent.push(made.expandedText); return true; } });
  app.pipeline.slots = () => [{ id: "s", roles: [{ at: "generation.seed", input: "seed" }], inputs: {} }, { id: "p", roles: [{ at: "generation.prompt", input: "text" }], inputs: {} }];
  app.pipeline.plainRun = (slots) => slots;
  app.selection.ids = ["a"];
  const text = doc.scenes[0].text || "";
  doc.scene_renders = { a: { media: { filename: "old.mp4" }, promptId: "p0", seed: 5, text, expandedText: "the drawn words" } };
  await app.runner.quickAB();
  doc.scene_renders = { a: { media: { filename: "old.mp4" }, promptId: "p0", seed: 5, text: "other text", expandedText: "the drawn words" } };
  await app.runner.quickAB();
  assert.equal(sent[0], "the drawn words");
  assert.notEqual(sent[1], "the drawn words");
});

test("Quick A/B says so when the prompt changed after the earlier clip was made", async () => {
  const { showCompare } = await import("./compare.js");
  const said = (changed) => { const win = showCompare({ pairs: [{ before: { filename: "a.mp4" }, after: { filename: "b.mp4" }, seed: 1, changed }], back() {} }); const text = win.node.textContent; win.close("done"); return text; };
  assert.match(said(false), /only the enhancements differ/);
  assert.match(said(true), /the prompt or the length was changed.*not only the enhancements/);
});

test("Quick A/B ends with the clip from before and the new clip, labelled, side by side", async () => {
  let n = 0;
  const { app, doc } = rig("idle", { generate: async () => true });
  Object.defineProperty(app.generate.run.state, "images", { get: () => [{ filename: `new${++n}.mp4` }] });
  app.pipeline.plainRun = (slots) => slots;
  app.selection.ids = ["a"];
  doc.scene_renders = { a: { media: { filename: "old.mp4" }, promptId: "p0", seed: 5 } };
  app.generate.run.state.promptId = "p1";
  await app.runner.quickAB();
  const dialog = [...document.querySelectorAll(".cx-modal")].pop();
  const vids = [...dialog.querySelectorAll("video")].map((v) => v.getAttribute("src"));
  assert.equal(vids.length, 2);
  assert.match(vids[0], /filename=old\.mp4/);
  assert.match(vids[1], /filename=new\d\.mp4/);
  const text = dialog.textContent;
  assert.match(text, /Before/);
  assert.match(text, /After: enhancements off, seed 5/);
  assert.match(doc.scene_renders.a.media.filename, /^new/);
  [...dialog.querySelectorAll("button")].find((b) => b.textContent.includes("Put the earlier clip back")).click();
  assert.equal(doc.scene_renders.a.media.filename, "old.mp4");
  assert.equal(doc.scene_renders.a.seed, 5);
});

test("Generate does not start while an upscale model is running, and starts again after", async () => {
  let queued = 0;
  const { app } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.has = new Set(["upscale.model"]);
  await app.runner.units(["a"], 1);
  assert.equal(queued, 0);
  assert.match(document.body.textContent, /upscale model is running/);
  app.has.delete("upscale.model");
  await app.runner.units(["a"], 1);
  assert.equal(queued, 1);
});

test("the Training preview waits for an upscale model too, and the server's word counts after a reload", async () => {
  let queued = 0;
  const { app } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.has = new Set();
  app.api.upscaleBusy = async () => ({ busy: true });
  const r = await app.runner.preview({ lora: "x.safetensors" });
  assert.match(r.error, /upscale model is running/);
  await app.runner.units(["a"], 1);
  assert.equal(queued, 0);
  app.api.upscaleBusy = async () => ({ busy: false });
  await app.runner.units(["a"], 1);
  assert.equal(queued, 1);
});

test("the Training preview tries the LoRA on the LoRA module, and says where to turn it on when it is missing", async () => {
  const { app } = rig("idle", { generate: async () => true });
  app.has = new Set();
  app.api.upscaleBusy = async () => ({ busy: false });
  const r = await app.runner.preview({ lora: "x.safetensors" });
  assert.match(r.error || "", /LoRA module is not in this pipeline|no scene|Open a project/);
  assert.doesNotMatch(r.error || "", /loader/i);
});

test("the Training preview uses the new project length without changing the saved LoRA selection", async () => {
  const requests = [];
  const { app, doc } = rig("idle", { generate: async (req) => { requests.push(req); return true; } });
  doc.scenes = [{ id: "a", text: "Fixture", frames_mode: "project" }];
  const slots = [
    { id: "size", inputs: { length: 97 }, roles: [{ at: "project.video", drives: "frames", input: "length" }] },
    { id: "module.lora", module: "lora", inputs: { file_1: "original.safetensors" } },
  ];
  app.pipeline.slots = () => slots;
  for (const length of [97, 129]) {
    doc.num_frames_per_scene = length;
    const result = await app.runner.preview({ lora: "training-preview.safetensors" });
    assert.equal(result.image?.filename, "a.mp4");
    assert.equal(requests.at(-1).inputs.size.length, length);
    assert.equal(requests.at(-1).slots[1].inputs.file_1, "training-preview.safetensors");
  }
  assert.equal(slots[1].inputs.file_1, "original.safetensors");
});

test("the Training preview runs with the LoRA module on, tells when it is queued and is dropped when no longer wanted", async () => {
  const requests = [];
  let cancelled = 0, queued = 0;
  const { app, doc } = rig("idle", { generate: async (req) => { requests.push(req); return true; }, cancel: () => { cancelled += 1; } });
  doc.scenes = [{ id: "a", text: "Fixture", frames_mode: "project" }];
  app.pipeline.slots = () => [{ id: "module.lora", module: "lora", inputs: {} }, { id: "s", roles: [{ at: "generation.seed", input: "seed" }], inputs: {} }];
  app.pipeline.keepOn = (slots, id) => slots.map((s) => ({ ...s, on: id }));
  await app.runner.preview({ lora: "a.safetensors", seed: 77, onQueued: () => { queued += 1; } });
  assert.equal(requests[0].slots[0].on, "lora");
  assert.equal(queued, 1);
  assert.equal(requests[0].inputs.s.seed, 77);
  const stopped = await app.runner.preview({ lora: "a.safetensors", wanted: () => false });
  assert.match(stopped.error, /stopped/);
  assert.equal(requests.length, 1);
  assert.equal(cancelled, 0);
});

test("the guided tour follows Generate when the queued state replaces its button", async (t) => {
  const { default: tour } = await import("../tour/index.js");
  let redraw, startTour;
  const { app, host } = rig("idle", { subscribe: (fn) => { redraw = fn; return () => {}; } });
  app.has = new Set();
  app.on = (fn) => { startTour = fn; return () => {}; };
  document.body.append(host);
  t.mock.method(window.HTMLElement.prototype, "getBoundingClientRect", () => ({
    x: 0, y: 0, width: 100, height: 24, top: 0, left: 0, right: 100, bottom: 24,
  }));
  const observer = globalThis.MutationObserver, raf = globalThis.requestAnimationFrame;
  globalThis.MutationObserver = window.MutationObserver;
  globalThis.requestAnimationFrame = window.requestAnimationFrame.bind(window);
  const stop = tour.setup({ app });
  try {
    startTour("tour.start");
    let first = document.querySelector(".cx-popover");
    if (!/Generate · |· Generate/.test(first?.textContent || "")) { [...first.querySelectorAll("button")].find((b) => b.textContent === "Next").click(); first = document.querySelector(".cx-popover"); }
    assert.match(first?.textContent || "", /Generate/);
    app.generate.run.state.phase = "queued";
    redraw();
    assert.match(host.querySelector("#funui-generate").textContent, /Queued/);
    for (let i = 0; i < 10 && first.isConnected; i++) await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(first.isConnected, false);
    assert.match(document.querySelector(".cx-popover")?.textContent || "", /Generate/);
  } finally {
    stop();
    host.remove();
    globalThis.MutationObserver = observer;
    globalThis.requestAnimationFrame = raf;
  }
});

test("the next shot waits while an upscale model runs", async () => {
  let queued = 0, busyNow = false, asked = 0;
  const { app } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.has = new Set();
  app.api.upscaleBusy = async () => { asked += 1; if (asked === 3) busyNow = true; return { busy: asked === 3 }; };       // free at the click and before the first shot, busy only right before queueing
  await app.runner.units(["a"], 1);
  assert.equal(queued, 1);
  assert.ok(busyNow && asked >= 4, "the shot asked again right before queueing and went on when the server said free");
});

test("the wait for an upscale model is said once per Generate, not once per shot", async () => {
  const seen = [];
  const watcher = new window.MutationObserver((rows) => rows.forEach((r) => r.addedNodes.forEach((n) => { for (const x of [n, ...(n.querySelectorAll ? n.querySelectorAll("*") : [])]) if (x.children && x.children.length === 0 && /Waiting for the upscale model/.test(x.textContent || "")) seen.push(x); })));
  watcher.observe(document.body, { childList: true, subtree: true });
  try {
    let asked = 0, queued = 0;
    const { app } = rig("idle", { generate: async () => { queued += 1; return true; } });
    app.has = new Set();
    app.api.upscaleBusy = async () => { asked += 1; return { busy: asked === 2 || asked === 5 }; };
    await app.runner.units(["a"], 3);
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(queued, 3);
    assert.ok(seen.length >= 1, "it was said");
    assert.equal(seen.length, 1, "said once although two shots waited");
  } finally { watcher.disconnect(); }
});

test("a busy check that errors does not block Generate, and Stop ends the wait", async () => {
  let queued = 0;
  const { app, host } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.has = new Set();
  app.api.upscaleBusy = async () => { throw new Error("down"); };
  await app.runner.units(["a"], 1);
  assert.equal(queued, 1, "an error counts as not busy");
  // busy for good: the second shot waits; pressing the Generating… button stops it
  let asked = 0;
  app.api.upscaleBusy = async () => { asked += 1; return { busy: asked > 1 }; };
  const run = app.runner.units(["a"], 2);
  await new Promise((r) => setTimeout(r, 300));
  [...host.querySelectorAll("button")].find((b) => /Stop/.test(b.textContent)).click();
  const t = Date.now();
  await run;
  assert.ok(Date.now() - t < 3500, "the wait ended with Stop");
  assert.equal(queued, 1, "no shot of the stopped run went");
});

test("a project opened while the backend's queue is being asked about is not run", async () => {
  let queued = 0;
  const { app, doc } = rig("idle", { generate: async () => { queued += 1; return true; } });
  app.has = new Set();
  app.api.upscaleBusy = async () => ({ busy: false });
  app.api.projectQueued = async () => { app.project.project = { ...doc, id: "Other" }; return false; };
  await app.runner.units(["a"], 1);
  assert.equal(queued, 0);
});

test("Generate reports video processing while an Upscale or Interpolate runs, and comes back when it ends", async () => {
  const { waitJob } = await import("../../shell/renders.js");
  const { host } = rig("idle");
  const go = () => host.querySelector("button");
  assert.match(go().textContent, /Generate/);
  assert.equal(go().disabled, false);
  let state = "running";
  const job = waitJob(async () => ({ state, media: { filename: "up.mp4" } }), "job-1", () => new Promise((r) => setTimeout(r, 5)));
  await new Promise((r) => setTimeout(r, 20));
  assert.match(go().textContent, /Processing…/);
  assert.equal(go().disabled, true);
  state = "done";
  await job;
  await new Promise((r) => setTimeout(r, 20));
  assert.match(go().textContent, /Generate/);
  assert.doesNotMatch(go().textContent, /Generating/);
  assert.equal(go().disabled, false);
});

test("after a page reload Generate reports the video processing still running", async () => {
  const { host } = rig("idle", {}, { toolJobs: async () => ({ running: ["j1"] }) });
  const go = () => host.querySelector("button");
  await new Promise((r) => setTimeout(r, 20));
  assert.match(go().textContent, /Processing…/);
  assert.equal(go().disabled, true);
});

test("right click Generate offers generation of the selected scene", async () => {
  const { host, app } = rig("idle");
  app.selection.ids = ["a"];
  // Redraw after changing the selection.
  app.generate.run.state.phase = "queued";
  app.generate.run.state.phase = "idle";
  host.querySelector("button").dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
  assert.match(document.body.textContent, /Generate selected/);
});

test("disconnected generation offers backend settings", async () => {
  const { app } = rig("idle", {}, { backend: async () => ({ phase: "none" }) });
  let page;
  app.openSettings = (id) => { page = id; };
  await app.runner.units(["a"]);
  assert.match(document.body.textContent, /Connect a backend/);
  [...document.querySelectorAll("button")].find((b) => b.textContent === "Open backend settings").click();
  assert.equal(page, "remote");
  (await import("../../composer/elements/notice.js"))._resetNotices();
});

test("a run reported lost that comes back with its result still lands on its scene", async () => {
  let hear;
  const { app, doc } = rig("idle", { DONE: "done", generate: async () => true, subscribe: (fn) => { hear = fn; return () => {}; },
    waitForTerminal: () => Object.assign(Promise.resolve("failed"), { cancel() {} }) });
  app.generate.run.state = { phase: "failed", promptId: "P1", images: [], error: { message: "The connected backend does not know this run" } };
  await app.runner.units([doc.scenes[0].id], 1);
  hear({ phase: "running", promptId: "P1", images: [] });
  hear({ phase: "done", promptId: "other", images: [{ filename: "stranger.mp4" }] });
  assert.ok(!(doc.scene_renders || {})[doc.scenes[0].id]);
  hear({ phase: "done", promptId: "P1", images: [{ filename: "back.mp4" }] });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(doc.scene_renders[doc.scenes[0].id].media.filename, "back.mp4");
});

test("a run found after a reload keeps the length, rate and prompt it was queued with", async () => {
  const { handlers, doc } = rig("done");
  doc.num_frames_per_scene = 193; doc.scenes[0].text = "edited since";
  handlers.adopt({ sceneId: "a", projectId: "P", made: { frames: 97, rate: 24, text: "as queued", expandedText: "longer" } });
  await new Promise((r) => setTimeout(r, 0));
  const take = doc.scene_variants.a.at(-1);
  assert.ok(Math.abs(take.secs - 97 / 24) < 1e-6, String(take.secs));
  assert.deepEqual([take.text, take.expandedText], ["as queued", "longer"]);
});

test("a first or last frame deleted from the bin is let go before anything is made", async () => {
  const sent = [];
  const { app, doc } = rig("idle", { generate: async (x) => { sent.push(x); return true; } }, { media: async () => ({ media: [{ id: "here" }] }) });
  Object.assign(doc.scenes[0], { first_frame: "gone", last_frame: "here" });
  await app.runner.units(["a"]);
  assert.deepEqual([doc.scenes[0].first_frame, doc.scenes[0].last_frame], [null, "here"]);
  assert.equal(sent[0].made.text, "x");
  assert.ok(sent[0].made.frames > 0);
});

test("the same request again adds no second take: the take it made is put on the clip with its rating, and that is said", async () => {
  const { app, doc } = rig("idle", { generate: async () => true });
  const take = (n, rating = "") => ({ media: { filename: `${n}.mp4` }, promptId: `p${n}`, rating });
  doc.scene_variants = { a: [take("a", "10"), take("b"), take("c")] };
  doc.scene_renders = { a: { media: { filename: "c.mp4" }, promptId: "pc" } };
  doc.scenes[0].rating = "1";
  app.generate.run.state.promptId = "pa";                    // the backend answers with the run that made a.mp4
  await app.runner.units(["a"], 1);
  assert.deepEqual(doc.scene_variants.a.map((t) => [t.media.filename, t.rating]), [["a.mp4", "10"], ["b.mp4", ""], ["c.mp4", "1"]]);
  assert.equal(doc.scene_renders.a.media.filename, "a.mp4");
  assert.equal(doc.scenes[0].rating, "10");
  assert.match(document.body.textContent, /same as for Take 1/);
});

test("a note about the pipeline is said once per Generate, and the page listens to every kind of message", async () => {
  const { readFileSync } = await import("node:fs");
  const { handlers } = rig("idle");
  const source = readFileSync(new URL("../../shell/generate.js", import.meta.url), "utf8");
  const kinds = [...source.matchAll(/(\w+): \[\]/g)].map((m) => m[1]);
  assert.ok(kinds.includes("warn"));
  assert.deepEqual(kinds.filter((k) => !handlers[k]), []);
  handlers.warn("Sharpness sits out."); handlers.warn("Sharpness sits out."); handlers.warn(null);
  assert.equal(document.body.textContent.split("Sharpness sits out.").length - 1, 1);
});

test("the page counts the scenes that still wait, and says so when it was loaded again before their turn", async () => {
  const kept = new Map(), was = globalThis.sessionStorage, seen = [], turns = [];
  Object.defineProperty(globalThis, "sessionStorage", { configurable: true, value: { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) } });
  try {
    const { app, doc } = rig("idle", { generate: async () => { seen.push([app.runner.waiting(), kept.size]); turns.push(app.runner.turn()); return true; } });
    doc.scenes = [{ id: "a", text: "x" }, { id: "b", text: "y" }, { id: "c", text: "z" }];
    await app.runner.units(["a", "b", "c"], 1);
    assert.deepEqual(seen, [[2, 1], [1, 1], [0, 0]]);
    assert.deepEqual([app.runner.waiting(), kept.size], [0, 0]);
    assert.deepEqual([turns, app.runner.turn()], [[{ scene: 1, left: 2 }, { scene: 2, left: 1 }, { scene: 3, left: 0 }], null]);
    kept.set("funui.generate-waiting", JSON.stringify({ pid: doc.id, units: ["b", "c"] }));
    const made = [], back = rig("idle", { generate: async (r) => { made.push(r.sceneId); return true; } });
    back.doc.id = doc.id;
    back.doc.scenes = [{ id: "a", text: "x" }, { id: "b", text: "y" }, { id: "c", text: "z" }];
    assert.match(document.body.textContent, /2 scenes were not started/);
    assert.equal(kept.size, 0, "said once");
    [...document.querySelectorAll("button")].find((b) => b.textContent === "Generate them").click();
    await new Promise((r) => setTimeout(r, 60));
    assert.deepEqual(made, ["b", "c"], "only the ones that were not made");
    assert.doesNotMatch(document.body.textContent, /2 scenes were not started/);
  } finally { Object.defineProperty(globalThis, "sessionStorage", { configurable: true, value: was }); }
});

test("scenes are made in the plan's order, and named by it, wherever their videos were moved to", async () => {
  const made = [], turns = [];
  const { app, doc } = rig("idle", { generate: async (r) => { made.push(r.sceneId); turns.push(app.runner.turn().scene); return true; } });
  doc.scenes = [{ id: "a", text: "x" }, { id: "b", text: "y" }, { id: "c", text: "z" }];
  doc.video_clips = [{ id: "v", scene_id: "a", media: { filename: "old.mp4" }, start_sec: 90, dur_sec: 2, in_sec: 0 }];
  app.actions.find((x) => x.id === "generate-all").run();
  await new Promise((r) => setTimeout(r, 80));
  assert.deepEqual([made, turns], [["a", "b", "c"], [1, 2, 3]]);
});

test("a scene that fails says how many after it were not started; a stopped run says nothing of the kind", async () => {
  const three = (end) => {
    const r = rig("idle", { generate: async () => true, waitForTerminal: () => Object.assign(Promise.resolve(end), { cancel() {} }) });
    r.doc.scenes = [{ id: "a", text: "x" }, { id: "b", text: "y" }, { id: "c", text: "z" }];
    return r.app;
  };
  const app = three("failed");
  app.generate.run.state.images = [];
  app.generate.run.state.error = { message: "Out of memory." };
  await app.runner.units(["a", "b", "c"]);
  assert.match(document.querySelector(".cx-notice-danger").textContent, /The 2 scenes after it were not started\./);
  document.querySelectorAll(".cx-toast").forEach((n) => n.remove());
  await three("cancelled").runner.units(["a", "b", "c"]);
  assert.doesNotMatch(document.body.textContent, /not started/);
});

test("nothing is made for a project that was deleted in another window", async () => {
  let runs = 0;
  const { app } = rig("idle", { generate: async () => { runs += 1; return true; } });
  app.project.gone = true;
  await app.runner.units(["a"]);
  assert.equal(runs, 0);
  assert.match(document.body.textContent, /deleted in another window/);
});

test("scenes that wait while another project is opened are said at once, with the way back, and Stop that reaches nobody is said", async () => {
  const { _resetNotices } = await import("../../composer/elements/notice.js");
  _resetNotices();
  let end, tell, sent = false, queued = 0;
  const { app, doc } = rig("idle", { generate: async () => { queued += 1; app.generate.run.state.phase = "running"; return true; }, cancel: async () => sent, waitForTerminal: () => Object.assign(new Promise((r) => { end = r; }), { cancel() {} }) });
  const host = document.createElement("div");
  app.on = (fn) => { tell = fn; return () => {}; };
  hub.setup({ host, app });
  doc.name = "Harbour"; doc.scenes = [{ id: "a", text: "x" }, { id: "b", text: "y" }, { id: "c", text: "z" }];
  const wait = () => new Promise((r) => setTimeout(r, 15));
  const run = app.runner.units(["a", "b", "c"]);
  await wait();
  assert.equal(app.runner.holds("P"), true);
  assert.equal(app.runner.elsewhere(), "");
  app.project.project = { id: "Q", name: "Other", scenes: [] }; tell("open");
  assert.equal(app.runner.elsewhere(), "Harbour");
  const card = () => (document.querySelector(".cx-notices") || document.body).textContent;
  assert.match(card(), /“Harbour” is still generating/);
  assert.match(card(), /2 scenes wait/);
  app.project.project = doc; tell("open");
  assert.doesNotMatch(card(), /still generating/);
  app.project.project = { id: "Q", name: "Other", scenes: [] }; tell("open");
  end("done"); await run;
  assert.equal(queued, 1);
  assert.doesNotMatch(card(), /still generating/);
  assert.match(card(), /“Harbour”: 2 scenes were not started/);
  assert.equal(app.runner.holds("P"), false);

  app.project.project = doc; app.generate.run.state.phase = "idle";
  const again = app.runner.units(["a"]);
  await wait();
  [...host.querySelectorAll("button")].find((b) => /Stop/.test(b.textContent)).click();
  await wait();
  assert.match(document.body.textContent, /Stop did not reach the backend/);
  end("cancelled"); await again;
  _resetNotices();
});

test("Quick A/B of several scenes names each one, plays one sound and puts back one scene at a time; the same video twice is said", async () => {
  const { app, doc } = rig("idle", { generate: async () => true });
  doc.scenes = [{ id: "x", text: "" }, { id: "a", text: "x" }, { id: "b", text: "y" }];
  let n = 0, same = false;
  Object.defineProperty(app.generate.run.state, "images", { get: () => [{ filename: same ? "old_a.mp4" : `new${Math.floor(n++ / 3)}_${n}.mp4` }] });
  app.pipeline.plainRun = (slots) => slots;
  app.selection.ids = ["a", "b"];
  doc.scene_renders = { a: { media: { filename: "old_a.mp4" }, promptId: "pa", seed: 5 }, b: { media: { filename: "old_b.mp4" }, promptId: "pb", seed: 6 } };
  app.generate.run.state.promptId = "p1";
  await app.runner.quickAB();
  const dialog = [...document.querySelectorAll(".cx-modal")].pop(), button = (re) => [...dialog.querySelectorAll("button")].filter((b) => re.test(b.textContent));
  assert.match(dialog.textContent, /Scene 2.*Scene 3/s);
  const vids = [...dialog.querySelectorAll("video")];
  vids.forEach((v) => { v.play = async () => { v.played_ = true; }; });
  button(/^Play both$/)[0].click();
  assert.deepEqual(vids.map((v) => [Boolean(v.played_), v.muted]).slice(0, 2), [[true, false], [true, true]]);
  assert.equal(vids.some((v, i) => i > 1 && v.played_), false);
  button(/^Put the earlier clip back$/)[1].click();
  assert.deepEqual([doc.scene_renders.a.media.filename === "old_a.mp4", doc.scene_renders.b.media.filename], [false, "old_b.mp4"]);
  button(/^Put all earlier clips back$/)[0].click();
  assert.equal(doc.scene_renders.a.media.filename, "old_a.mp4");
  same = true; app.selection.ids = ["a"]; app.generate.run.state.phase = "done"; app.generate.run.state.promptId = "p2";
  await app.runner.quickAB();
  assert.match(document.body.textContent, /the very same video/);
});

test("a run started with nothing picked picks Scene 1, and one with a pick keeps it", async () => {
  const { app } = rig("idle", { generate: async () => true });
  await app.runner.units(["a"], 1);
  assert.deepEqual(app.selection.ids, ["a"]);
  app.selection.ids = ["b"];
  await app.runner.units(["a"], 1);
  assert.deepEqual(app.selection.ids, ["b"]);
});

const clip = (id, scene_id, start_sec, dur_sec, more = {}) => ({ id, scene_id, start_sec, dur_sec, in_sec: 0, file_sec: dur_sec, media: { filename: `${id}.mp4`, subfolder: "", type: "output" }, effects: {}, ...more });
/** Two scenes of 4 s; what an ordinary edit did is counted, for those are the steps Undo takes back. */
const landing = (over = {}) => {
  let n = 0;
  const r = rig("idle", { generate: async () => { n += 1; r.app.generate.run.state = { phase: "idle", images: [{ filename: `new${n}.mp4` }], promptId: `new${n}` }; return true; } });
  const { doc, app } = r, copy = {}, steps = [];
  Object.assign(doc, { name: "Harbour", num_frames_per_scene: 100, scenes: [{ id: "a", text: "x" }, { id: "b", text: "y" }], video_clips: [], ...over });
  Object.assign(copy, structuredClone(doc));
  app.project.edit = (fn) => { const did = fn(doc); if (did) steps.push(1); return did; };
  app.project.addMadeTo = async (_id, fn) => { const ok = fn(doc); fn(copy, true); return ok; };
  return { ...r, copy, steps, row: (p = doc) => [...p.video_clips].sort((x, y) => x.start_sec - y.start_sec).map((k) => [k.media ? k.media.filename : k.media_ref, k.start_sec, k.dur_sec, k.in_sec]) };
};

test("new videos land where their scenes start; into free places without a step of Undo, in every version Undo can reach", async () => {
  const { app, row, copy, steps } = landing();
  await app.runner.units(["a", "b"]);
  assert.deepEqual(row(), [["new1.mp4", 0, 4, 0], ["new2.mp4", 4, 4, 0]]);
  assert.deepEqual([row(copy), steps.length], [row(), 0]);
});

test("a new video over the scene's old one is one step of Undo and says nothing", async () => {
  (await import("../../composer/elements/notice.js"))._resetNotices();
  const { app, row, copy, steps } = landing({ video_clips: [clip("old", "a", 0, 4), clip("next", "b", 4, 4)] });
  await app.runner.units(["a"]);
  assert.deepEqual(row(), [["new1.mp4", 0, 4, 0], ["next.mp4", 4, 4, 0]]);
  assert.deepEqual([row(copy), steps.length], [[["old.mp4", 0, 4, 0], ["next.mp4", 4, 4, 0]], 1]);
  assert.equal(copy.scene_variants.a.at(-1).media.filename, "new1.mp4", "after Undo the new one is still a take of its scene");
  assert.doesNotMatch(document.body.textContent, /was replaced/);
});

test("a new video that reaches into another one replaces its start, moves nothing, and that is said", async () => {
  (await import("../../composer/elements/notice.js"))._resetNotices();
  const { app, row } = landing({ scenes: [{ id: "a", text: "x", frames_mode: "custom", frames: 150 }, { id: "b", text: "y" }], video_clips: [clip("old", "a", 0, 4), clip("next", "b", 4, 4), clip("bin", null, 8, 2, { media: null, media_ref: "m" })] });
  await app.runner.units(["a"]);
  assert.deepEqual(row(), [["new1.mp4", 0, 6, 0], ["next.mp4", 6, 2, 2], ["m", 8, 2, 0]]);
  assert.match(document.body.textContent, /The new video of Scene 1 replaced 2\.0 s of Scene 2's video\. Undo brings it back/);
});

test("when the scene it reached into is made in the same run there is nothing to say", async () => {
  (await import("../../composer/elements/notice.js"))._resetNotices();
  const { app, row } = landing({ scenes: [{ id: "a", text: "x", frames_mode: "custom", frames: 150 }, { id: "b", text: "y" }], video_clips: [clip("next", "b", 4, 4)] });
  await app.runner.units(["a", "b"]);
  assert.deepEqual(row(), [["new1.mp4", 0, 6, 0], ["new2.mp4", 6, 4, 0]]);
  assert.doesNotMatch(document.body.textContent, /was replaced/);
});

test("Generate takes the scene's place back from a video that was moved or put there by hand", async () => {
  (await import("../../composer/elements/notice.js"))._resetNotices();
  const { app, row } = landing({ video_clips: [clip("bin", null, 1, 6, { media: null, media_ref: "m" })] });
  await app.runner.units(["b"]);
  assert.deepEqual(row(), [["m", 1, 3, 0], ["new1.mp4", 4, 4, 0]]);
  assert.match(document.body.textContent, /The new video of Scene 2 replaced 3\.0 s of “a video from the bin”/);
});

test("the same take that is already in its place stays as it was cut and set", async () => {
  const { app, doc, steps } = landing({ video_clips: [clip("new1", "a", 0, 4, { promptId: "new1", audio_volume: 0.3 })], scene_variants: { a: [{ media: { filename: "new1.mp4", subfolder: "", type: "output" }, promptId: "new1", rating: "", secs: 4 }] } });
  const was = structuredClone(doc.video_clips);
  await app.runner.units(["a"]);
  assert.deepEqual(doc.video_clips, was);
  assert.equal(steps.length, 0);
});

test("a run says how its prompt was typed, for the settings inside the video; switched off in the project, it says to leave them out", async () => {
  const sent = [];
  const { app, doc } = rig("idle", { generate: async (a) => { sent.push(a); return true; } });
  app.pipeline.slots = () => [{ id: "p", roles: [{ at: "generation.prompt", input: "text" }], inputs: {} }];
  Object.assign(doc, { anchor: "Film.", postfix: "" });
  const old = globalThis.fetch;
  globalThis.fetch = async (url, init) => (String(url).endsWith("/prompt/expand") ? { ok: true, json: async () => { const b = JSON.parse(init.body); return { text: `${b.anchor} ${b.text}` }; } } : old(url, init));
  try {
    await app.runner.units(["a"]);
    doc.editor_settings = { ...(doc.editor_settings || {}), video_recipe: false };
    await app.runner.units(["a"]);
  } finally { globalThis.fetch = old; }
  assert.deepEqual(sent.map((s) => [s.made.typed, s.made.recipe]), [[{ text: "x", anchor: "Film.", postfix: "" }, undefined], [{ text: "x", anchor: "Film.", postfix: "" }, false]]);
});
