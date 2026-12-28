import test, { mock } from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { _resetNotices } from "../../composer/elements/notice.js";
import { createDom } from "../../shell/dom.js";
import { split } from "../../shell/clips.js";
import { stepTake } from "../../shell/takes.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => { _resetNotices(); teardownDom(); });

// A project with one rendered scene and the Upscale button on: pressing it runs one job with the model file or with RTX.
function rig(model, upscaleJob) {
  const media = { filename: "a.mp4", subfolder: "", type: "output" };
  const doc = { id: "P", scenes: [{ id: "a", text: "x" }], scene_renders: { a: { media } }, editor_settings: { upscaleMode: "button", upscaleModel: model } };
  const project = { project: doc, get scenes() { return doc.scenes; }, selected: doc.scenes[0], edit: (fn) => fn(doc), addMadeTo: async (_id, fn) => fn(doc),
    pref: (k, d) => (doc.editor_settings[k] ?? d), setPref() {}, onChange: () => () => {}, subscribe: () => () => {} };
  const has = new Set();
  const app = { dom: createDom(), project, selection: { focus: "a", ids: ["a"] }, has, api: { upscaleModels: async () => ({ models: [model], rtx: null }), upscale: async () => ({ job_id: "j" }), upscaleJob: upscaleJob, stopJob() {} },
    editorSettings: [], on: () => () => {}, openSettings() {} };
  const host = document.createElement("div");
  hub.setup({ host, app });
  return { app, host, has };
}

test("the upscale-model flag is up while a model job runs and down after it, also when it fails", async () => {
  let release, seen = [];
  const { host, has } = rig("4x.safetensors", () => new Promise((r) => { release = r; }));
  const press = () => host.querySelector("button");
  press().click();
  await new Promise((r) => setTimeout(r, 1300));       // the job is polled after a second
  seen.push(has.has("upscale.model"));
  release({ state: "error", detail: "boom" });
  await new Promise((r) => setTimeout(r, 100));
  seen.push(has.has("upscale.model"));
  assert.deepEqual(seen, [true, false]);
});


test("with RTX, a change of width leaves the other fields where they are, a change of quality shows its own rows", async () => {
  const { app } = rig("", async () => ({}));
  const kept = { upscaleMode: "button", upscaleEngine: "rtx", upscaleRtx: { resize: "size" } };
  Object.assign(app.project, { pref: (k, d) => kept[k] ?? d, setPref: (k, v) => { kept[k] = v; } });
  app.api.upscaleModels = async () => ({ models: [], rtx: { qualities: ["high"] }, rtx_offered: true });
  const page = app.editorSettings[0]();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 10));
  const field = (name) => page.node.querySelector(`input[aria-label="${name}"]`), height = field("Height");
  assert.ok(height);
  field("Width").value = "1280"; field("Width").dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.equal(kept.upscaleRtx.width, 1280);
  assert.equal(field("Height"), height, "the next field is still the same one");
  page.node.remove();
});

test("an upscale of a take that is not on the clip any more says so, instead of naming the clip", async () => {
  let release;
  const { app, host } = rig("4x.safetensors", () => new Promise((r) => { release = r; })), doc = app.project.project;
  doc.scene_variants = { a: [{ media: doc.scene_renders.a.media }, { media: { filename: "b.mp4", subfolder: "", type: "output" } }] };
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 1300));
  doc.scene_renders.a = { media: doc.scene_variants.a[1].media };                  // another take was picked meanwhile
  release({ state: "done", media: { filename: "a_big.mp4", subfolder: "", type: "output" } });
  await new Promise((r) => setTimeout(r, 100));
  assert.match(document.body.textContent, /the larger video is in Takes/);
  assert.equal(doc.scene_renders.a.media.filename, "b.mp4");
});

test("the settings page says why RTX cannot run, or that the backend does not answer", async () => {
  const page = async (answer) => {
    const { app } = rig("m");
    app.project.project.editor_settings.upscaleEngine = "rtx";
    app.api.upscaleModels = async () => answer;
    const made = app.editorSettings.map((f) => (typeof f === "function" ? f : f.build)()).at(-1);
    await new Promise((r) => setTimeout(r, 0));
    return made.node.textContent;
  };
  assert.match(await page({ models: [], rtx: null, rtx_offered: true, why: "This server has no NVIDIA card." }), /has no NVIDIA card/);
  assert.match(await page({ models: [], rtx: null, rtx_offered: false, why: "" }), /does not answer/);
});

/** The hub on "Always", with the files it was asked to upscale. */
function always(doc) {
  const asked = [], heard = [];
  const project = { project: doc, get scenes() { return doc.scenes; }, selected: doc.scenes[0], edit: (fn) => fn(doc), addMadeTo: async (_id, fn) => fn(doc), pref: (k, d) => doc.editor_settings[k] ?? d, setPref() {} };
  const app = { dom: createDom(), project, selection: { focus: "a", ids: ["a"] }, has: new Set(), editorSettings: [], openSettings() {}, on: (fn) => { heard.push(fn); return () => {}; },
    api: { upscaleModels: async () => ({ models: ["m"], rtx: null }), upscale: async (media) => { asked.push(media.filename); return { job_id: "j" }; }, upscaleJob: () => new Promise(() => {}), stopJob() {} } };
  hub.setup({ host: document.createElement("div"), app });
  return { asked, open: (pr) => { project.project = pr; }, change: async () => { heard.forEach((f) => f("change")); await new Promise((r) => setTimeout(r, 10)); } };
}

test("Always upscales a finished render, not a clip that was split or a take stepped back to", async () => {
  const file = (filename) => ({ filename, subfolder: "", type: "temp" });
  const doc = { id: "P", frame_rate: 24, num_frames_per_scene: 97, editor_settings: { upscaleMode: "always", upscaleModel: "m" }, scenes: [{ id: "a", text: "x" }],
    scene_renders: { a: { media: file("t2.mp4"), promptId: "p2" } }, scene_variants: { a: [{ media: file("t1.mp4"), promptId: "p1" }, { media: file("t2.mp4"), promptId: "p2" }] },
    video_clips: [{ id: "v", scene_id: "a", media: file("t2.mp4"), promptId: "p2", start_sec: 0, dur_sec: 4, in_sec: 0, file_sec: 4 }] };
  const { asked, change } = always(doc);
  await change();
  assert.ok(split(doc, "v", 2));
  await change();
  stepTake(doc, doc.scenes[0], -1);
  await change();
  assert.deepEqual(asked, []);
  doc.scene_renders.a = { media: file("new.mp4"), promptId: "p3" };
  doc.scene_variants.a.push({ media: file("new.mp4"), promptId: "p3" });
  await change(); await change();
  assert.deepEqual(asked, ["new.mp4"]);
});

test("Always also upscales a render that finished while another project was open, once, and nothing the project had before", async () => {
  const file = (filename) => ({ media: { filename, subfolder: "", type: "temp" } });
  const make = (id, name) => ({ id, frame_rate: 24, num_frames_per_scene: 97, editor_settings: { upscaleMode: "always", upscaleModel: "m" }, scenes: [{ id: "a", text: "x" }], scene_renders: { a: file(name) }, scene_variants: { a: [file(name)] } });
  const first = make("P", "old.mp4"), other = make("Q", "else.mp4");
  const { asked, change, open } = always(first);
  await change();
  open(other); await change();
  first.scene_renders.a = file("late.mp4"); first.scene_variants.a.push(file("late.mp4"));          // the run of P ends now
  await change();
  assert.deepEqual(asked, []);
  open(structuredClone(first)); await change(); await change();
  assert.deepEqual(asked, ["late.mp4"]);
  open(null); await change(); open(other); await change(); open(first); await change();
  assert.deepEqual(asked, ["late.mp4"]);
});

test("an upscale from before a reload is waited for and goes on its clip", async () => {
  const was = { filename: "a.mp4", subfolder: "", type: "output" }, out = { filename: "a_up.mp4", subfolder: "funui_upscaled", type: "temp" };
  const doc = { id: "P", scenes: [{ id: "a", text: "x" }], scene_renders: { a: { media: was } }, editor_settings: {} }, told = [], ids = [];
  const project = { project: null, pref: (k, d) => d, addMadeTo: async (id, fn) => { ids.push(id); return fn(doc); } };
  let changed;
  const app = { dom: createDom(), project, selection: { focus: "a", ids: ["a"] }, has: new Set(), editorSettings: [], on: (fn) => { changed = fn; return () => {}; }, openSettings() {},
    api: { toolJobsLeft: async (tool) => [{ job_id: "j", media: was, project_id: "P", tool }], toolJobTold: async (id) => told.push(id), upscaleJob: async () => ({ state: "done", media: out }), stopJob() {} } };
  hub.setup({ host: document.createElement("div"), app });
  assert.deepEqual(ids, []);
  project.project = { id: "Q", scenes: [] };                     // another project is open: the result still goes to its own
  changed(); changed();
  await new Promise((r) => setTimeout(r, 1300));
  assert.deepEqual([ids, told, doc.scene_renders.a.media.filename], [["P"], ["j"], "a_up.mp4"]);
});

test("with several clips picked, the button upscales each of their videos once", async () => {
  const { app, host } = rig("4x.safetensors", () => new Promise(() => {})), doc = app.project.project;
  const asked = [];
  doc.scene_renders.a = { media: { filename: "one.mp4", subfolder: "", type: "output" } };
  doc.scenes.push({ id: "b", text: "y" }, { id: "c", text: "no render" });
  doc.scene_renders.b = { media: { filename: "two.mp4", subfolder: "", type: "output" } };
  app.api.upscale = async (media) => { asked.push(media.filename); return { job_id: media.filename }; };
  app.selection.ids = ["a", "b", "c"];
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 20));
  assert.deepEqual(asked, ["one.mp4", "two.mp4"]);
});
