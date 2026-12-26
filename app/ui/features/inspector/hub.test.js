import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { createDom } from "../../shell/dom.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => teardownDom());

test("a scene's text changed elsewhere (the Story box) shows in the Prompt box, but not under the caret", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "old" }], scene_renders: {} };
  const p = { project: doc, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  const box = () => [...host.querySelectorAll("textarea")][0];
  assert.equal(box().value, "old");
  doc.scenes[0].text = "from story";
  fire("change");
  assert.equal(box().value, "from story");
  box().focus();
  doc.scenes[0].text = "while typing";
  fire("change");
  assert.equal(box().value, "from story");          // not rebuilt under the caret
  box().blur();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(box().value, "while typing");        // caught up once the focus left
});

test("the Project tab shows a prefix changed elsewhere, but not under the caret", async () => {
  let fire;
  const doc = { id: "P", name: "one", anchor: "old prefix", negative: "", postfix: "", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "" }], scene_renders: {}, editor_settings: { "fold_project-prompt": true } };
  const p = { project: doc, video: {}, get anchor() { return doc.anchor; }, get negative() { return ""; }, get postfix() { return doc.postfix; }, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    pref: (_k, fallback) => fallback, setPref: () => {}, setField: () => {}, setVideo: () => {}, setAnchor: (v) => { doc.anchor = v; fire("change"); }, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  [...host.querySelectorAll("button, [role=radio]")].find((b) => b.textContent.trim() === "Project").click();
  const box = () => [...host.querySelectorAll("textarea")].find((t) => /prefix/i.test(t.getAttribute("aria-label") || "") || t.value.includes("prefix"));
  assert.equal(box().value, "old prefix");
  p.setAnchor("new prefix");
  assert.equal(box().value, "new prefix");
  box().focus();
  p.setAnchor("prefix while typing");
  assert.equal(box().value, "new prefix");
  box().blur();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(box().value, "prefix while typing");
  host.remove();
});

test("typing in the Prompt box, then pressing a button in the panel, does not rebuild the button out from under the click", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "old" }], scene_renders: {} };
  const p = { project: doc, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  const box = host.querySelector("textarea");
  box.focus();
  doc.scenes[0].text = "typed here"; fire("change");                 // the box's own edit, as setText would announce it
  const button = box.closest("[aria-label=Properties]") ? [...box.closest("[aria-label=Properties]").querySelectorAll("button, input[type=checkbox]")].find((b) => b !== box) : null;
  assert.ok(button, "a control inside the panel body");
  button.focus();                                                     // the mouse-down moves focus to it
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(button.isConnected, "the pressed button is still there for its mouse-up");
  host.remove();
});

test("the project's Video input card switches on and shows its controls, and the scene has none of its own", async () => {
  let fire;
  const calls = [];
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  const p = { project: doc, video: {}, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, setField: (k, v) => { calls.push([k, v]); doc[k] = v; fire("change"); }, setVideo: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  assert.ok(!host.textContent.includes("Video input"), "nothing about it on the Scene tab");
  [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  assert.ok(host.textContent.includes("Video input"));
  const nth = () => host.querySelector("[aria-label='Every Nth frame']");
  assert.ok(nth().disabled, "shown, but greyed while the card is off");
  const sw = [...host.querySelectorAll("input[role=switch]")].find((i) => i.closest(".cx-toggle-row").textContent.includes("Prepare video inputs"));
  sw.checked = true; sw.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.equal(calls[0][0], "video_input");
  assert.equal(calls[0][1].on, true);
  assert.ok(!nth().disabled && nth().value === "1" && host.textContent.includes("Skip first") && host.textContent.includes("Cut last"));
  host.remove();
});

test("the Project tab flips width and height in one undo step", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, video: { width: 768, height: 512 }, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  let edits = 0;
  const p = { project: doc, video: doc.video, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, setField: () => {}, setVideo: () => {}, edit: (fn) => { edits++; const r = fn(doc); fire("change"); return r; } };
  const slots = [{ roles: [{ at: "project.video", input: "width", label: "Width" }, { at: "project.video", input: "height", label: "Height" }], inputs: { width: 768, height: 512 } }];
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {}, pipeline: { slots: () => slots } } });
  [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  const button = () => [...host.querySelectorAll("button")].find((b) => b.textContent.includes("Flip"));
  assert.ok(button(), "the flip button is on the Project tab");
  button().click();
  assert.deepEqual([doc.video.width, doc.video.height], [512, 768]);
  assert.equal(edits, 1);
  host.remove();
});

test("the Video input card flips its width and height", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, video_input: { on: true, width: 1280, height: 720 }, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  const p = { project: doc, video: {}, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, setField: (k, v) => { doc[k] = v; fire("change"); }, setVideo: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {}, pipeline: { slots: () => [] } } });
  [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  [...host.querySelectorAll("button")].find((b) => b.textContent.includes("Flip")).click();
  assert.deepEqual([doc.video_input.width, doc.video_input.height], [720, 1280]);
  host.remove();
});

test("the Project tab offers Short side / Long side only when the pipeline fits a picture's shape to the size, and saves the choice", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, resolution_basis: "area", video: { width: 1344, height: 768 }, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  const set = [];
  const p = { project: doc, video: doc.video, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, setField: (k, v) => { set.push([k, v]); doc[k] = v; fire("change"); }, setVideo: () => {}, edit: (fn) => fn(doc) };
  const size = [{ at: "project.video", input: "width", label: "Width" }, { at: "project.video", input: "height", label: "Height" }];
  let slots = [{ roles: size, inputs: { width: 768, height: 512 } }];
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {}, pipeline: { slots: () => slots } } });
  const tab = () => [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  tab();
  assert.ok(!host.textContent.includes("Fit size to"), "a model that takes no picture's shape has nothing to choose");
  slots = [{ roles: [...size, { at: "project.resolution_basis", input: "basis" }], inputs: { width: 768, height: 512 } }];
  fire("change");
  tab();
  assert.ok(host.textContent.includes("Fit size to") && host.textContent.includes("Pixel count"), "the choice is on the Project tab");
  const shown = [...host.querySelectorAll("input")].map((i) => i.value);
  assert.ok(shown.includes("1344") && shown.includes("768"), "the project's own size shows");
  host.remove();
});

test("a group opened in the panel stays open when the panel redraws", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  const p = { project: doc, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  const group = () => [...host.querySelectorAll("details")].find((d) => d.textContent.includes("Video input"));
  assert.equal(group().open, false, "closed to begin with");
  group().open = true;
  group().dispatchEvent(new window.Event("toggle"));
  doc.name = "renamed"; fire("change");
  assert.equal(group().open, true);
  host.remove();
});

test("for a model that makes pictures, Frames say how long a picture stays, and First frame is the picture to edit", async () => {
  let fire;
  const doc = { id: "P", frame_rate: 1, num_frames_per_scene: 1, video: { width: 768, height: 512 }, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  const p = { project: doc, video: doc.video, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: () => {}, setField: () => {}, setVideo: () => {}, edit: (fn) => fn(doc) };
  const size = { id: "a", roles: [{ at: "project.video", input: "width", label: "Width" }], inputs: { width: 768 } };
  let slots = [size, { id: "first", roles: [{ at: "assets.first_frame", input: "media_id" }] }];
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {}, pipeline: { slots: () => slots } } });
  const words = () => [...host.querySelectorAll("details")].filter((d) => !d.textContent.includes("Prepare video inputs")).map((d) => d.textContent).join(" ");
  assert.match(words(), /How long the picture stays on the timeline/);
  assert.match(words(), /The picture to edit/);
  [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  assert.match(words(), /How long each picture stays on the timeline/);
  assert.ok(words().includes("Width"), "the size is still there");
  slots = [size, { id: "size", roles: [{ at: "project.video", input: "length", drives: "frames" }] }];
  fire("change");
  assert.doesNotMatch(words(), /picture stays/);
  host.remove();
});

test("first and last frame can be cleared independently from Pictures", () => {
  let fire;
  const scene = { id: "shot", first_frame: "start", last_frame: "end" };
  const doc = { id: "P", scenes: [scene] };
  const project = {
    project: doc, scenes: doc.scenes, selected: scene, selectedId: scene.id,
    setScene: (id, key, value) => {
      assert.equal(id, scene.id);
      scene[key] = value;
      fire("change");
    },
  };
  const slots = [{ roles: [{ at: "assets.first_frame" }, { at: "assets.last_frame" }] }];
  const api = { media: async () => ({ media: [] }) };
  const host = document.createElement("div");
  document.body.append(host);
  const stop = hub.setup({ host, app: { dom: createDom(), project, api, say: () => {}, pipeline: { slots: () => slots },
    on: (fn) => { fire = fn; return () => {}; } } });
  try {
    const clear = (which) => host.querySelector(`button[aria-label="Clear ${which} frame"]`);
    clear("first").click();
    assert.equal(scene.first_frame, null);
    assert.equal(scene.last_frame, "end");
    assert.equal(clear("first").disabled, true);          // it keeps its place, so nothing beside it moves
    clear("last").click();
    assert.equal(scene.last_frame, null);
    assert.equal(clear("last").disabled, true);
  } finally {
    stop();
    host.remove();
  }
});

test("guide frames: added from the bin, timed, loosened and removed, only for a model that takes them", () => {
  let fire;
  const scene = { id: "shot", guide_frames: [{ media: "m1", at: 1, strength: 1 }, { media: "m2", at: 9, strength: 1 }] };
  const doc = { id: "P", scenes: [scene], num_frames_per_scene: 121, frame_rate: 24 };
  const project = { project: doc, scenes: doc.scenes, selected: scene, selectedId: scene.id, setScene: (_id, key, value) => { scene[key] = value; fire("change"); } };
  let slots = [{ roles: [{ at: "assets.guide_1" }] }];
  const host = document.createElement("div");
  document.body.append(host);
  const stop = hub.setup({ host, app: { dom: createDom(), project, api: { media: async () => ({ media: [] }) }, say: () => {}, pipeline: { slots: () => slots },
    on: (fn) => { fire = fn; return () => {}; } } });
  try {
    assert.match(host.textContent, /2 set/);
    assert.match(host.textContent, /Past the end of this 5\.0 s clip/);
    const type = (label, v) => { const el = host.querySelector(`input[aria-label="${label}"]`); el.value = v; el.dispatchEvent(new window.Event("change", { bubbles: true })); };
    type("Time of guide frame 1", "2.5");
    type("Strength of guide frame 1", "0.4");
    assert.deepEqual(scene.guide_frames[0], { media: "m1", at: 2.5, strength: 0.4 });
    host.querySelector('button[aria-label="Remove guide frame 2"]').click();
    assert.deepEqual(scene.guide_frames.map((g) => g.media), ["m1"]);
    slots = [{ roles: [{ at: "assets.first_frame" }] }];
    scene.excluded = true;
    fire("change");
    assert.doesNotMatch(host.textContent, /Guide frame/);
  } finally {
    stop();
    host.remove();
  }
});

test("a cut shows and changes the pictures of the whole uncut scene, which is what Generate uses", async () => {
  const { sceneRows } = await import("./scene.js");
  const { ownerOf } = await import("../../shell/scenes.js");
  const root = { id: "a", first_frame: "now", references: ["r1", "r2"] }, cut = { id: "b", gen_unit_id: "a", cut_offset_frames: 49, first_frame: "stale", references: [] };
  const doc = { id: "P", scenes: [root, cut] }, set = [];
  const p = { project: doc, scenes: doc.scenes, selected: cut, setScene: (id, key, value) => { set.push(id); ownerOf(doc, doc.scenes.find((s) => s.id === id))[key] = value; } };
  const host = document.createElement("div");
  const rows = sceneRows(p, { say() {}, api: { media: async () => ({ media: [] }) }, pipeline: { slots: () => [{ roles: [{ at: "assets.first_frame" }] }] } });
  host.append(...rows.filter(Boolean).map((r) => r.node));
  assert.match(host.textContent, /3 set/);
  host.querySelector('button[aria-label="Clear first frame"]').click();
  assert.deepEqual([root.first_frame, cut.first_frame, set], [null, "stale", ["a"]]);
});

function panel(doc, extra = {}) {
  let fire;
  const p = { project: doc, video: {}, anchor: "", postfix: "", get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a",
    setText: () => {}, setScene: (id, k, v) => { doc.scenes[0][k] = v; fire("change"); }, setField: () => {}, setVideo: (k, v) => { doc.video = { ...doc.video, [k]: v }; p.video = doc.video; fire("change"); }, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  const app = { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: { media: async () => ({ media: [] }) }, say: () => {}, sceneSections: [], ...extra };
  return { host, app, start: () => hub.setup({ host, app }) };
}

test("a scene with several takes shows them in the panel", async () => {
  const take = (n) => ({ media: { filename: `${n}.mp4` }, promptId: `p${n}`, rating: "" });
  const { host, app, start } = panel({ id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "x" }], scene_renders: { a: take(2) }, scene_variants: { a: [take(1), take(2)] } });
  const off = (await import("../takes/index.js")).default.setup({ host: document.createElement("div"), app: { ...app, selection: { ids: [] }, runner: {} } });
  start();
  assert.match(host.textContent, /Take 2 of 2/);
  off(); host.remove();
});

test("a video clip shows its file instead of settings that only generated scenes have", () => {
  const { host, start } = panel({ id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "v", text: "", source: { type: "video", media_ref: "m9" } }], scene_renders: {} });
  start();
  assert.match(host.textContent, /Video clip/);
  assert.equal(host.querySelector("textarea"), null);
  assert.equal([...host.querySelectorAll("summary")].some((s) => /Pictures|Length/.test(s.textContent)), false);
  host.remove();
});

test("every picture of a scene can be taken off again where it was picked", () => {
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "x", source_image: "m1", references: ["m1", "m2"] }], scene_renders: {} };
  const { host, start } = panel(doc);
  start();
  const press = (label) => host.querySelector(`button[aria-label="${label}"]`).click();
  press("Clear aspect ratio source");
  press("Clear references");
  assert.deepEqual([doc.scenes[0].source_image, doc.scenes[0].references], [null, []]);
  assert.equal([...host.querySelectorAll('button[aria-label^="Clear"]')].every((b) => b.disabled), true);
  host.remove();
});

test("Width lands on a size the model takes; with Full control it is left as typed", () => {
  const slots = [{ id: "size", inputs: { width: 1280, height: 768 }, roles: ["width", "height"].map((input) => ({ at: "project.video", input, label: input, sides: [32, 64, 2048] })) }];
  for (const [free, typed, kept] of [[false, "650", 640], [false, "9000", 2048], [true, "650", 650]]) {
    const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, video: {}, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
    const { host, start } = panel(doc, { pipeline: { slots: () => slots, subscribe: () => () => {}, currentValues: () => ({ full_control: { enabled: free } }), activeModules: () => [] } });
    start();
    [...host.querySelectorAll("button, input")].find((b) => b.textContent === "Project" || b.value === "project").click();
    const box = host.querySelector('input[aria-label="width"]');
    box.value = typed; box.dispatchEvent(new window.Event("change", { bubbles: true }));
    assert.equal(doc.video.width, kept);
    host.remove();
  }
});

test("every text box for prompts gets shortcut completion", async () => {
  const { BOXES } = await import("../autocomplete/index.js");
  const { host, start } = panel({ id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "x", anchor: "own" }], scene_renders: {} });
  start();
  const names = () => [...host.querySelectorAll("textarea")].map((b) => b.getAttribute("aria-label"));
  const seen = names();
  [...host.querySelectorAll("button, input")].find((b) => b.textContent === "Project" || b.value === "project").click();
  seen.push(...names());
  assert.ok(seen.length >= 3, seen.join());
  assert.deepEqual(seen.filter((name) => !BOXES.has(name) && !/variable|note/i.test(name)), []);
  host.remove();
});

test("the timeline sets a scene's length, never its rate: FPS offers no trim, and Frames only once an edge was pulled", () => {
  let fire;
  const scene = { id: "a", text: "x", fps_mode: "timeline", fps: 10 };
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [scene], scene_renders: {} };
  const p = { project: doc, video: {}, get scenes() { return doc.scenes; }, get selected() { return scene; }, selectedId: "a", setText: () => {}, setScene: () => {}, setField: () => {}, setVideo: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  const options = (label) => [...host.querySelector(`select[aria-label="${label}"]`).options].map((o) => o.textContent);
  assert.deepEqual(options("FPS"), ["Project default", "Custom"]);
  assert.equal(host.querySelector('[aria-label="FPS (custom)"]').value, "10", "a rate kept under that name is shown");
  assert.deepEqual(options("Frames"), ["Project default", "Custom"]);
  scene.frames_mode = "timeline"; scene.frames = 30; fire("change");
  assert.deepEqual(options("Frames"), ["Project default", "Timeline trim", "Custom"]);
  host.remove();
});

test("a scene with a first frame and references says which of them the enhancer sees", async () => {
  const { sceneRows } = await import("./scene.js");
  const { kinds } = await import("../../shell/bin.js");
  kinds.set("pic", "image"); kinds.set("snd", "audio");
  const roles = (...at) => [...at.map((a) => ({ roles: [{ at: a }] })), { roles: [{ at: "size.length", drives: "frames" }] }];
  const video = roles("assets.first_frame", "assets.last_frame", "assets.reference_1");
  const said = (scene, slots, fixed) => {
    const sc = { id: "s", text: "", source: {}, ...scene }, project = { scenes: [sc], fixed_references: fixed, video: {} };
    const p = { project, scenes: project.scenes, selected: sc, setText() {}, setScene() {}, edit() {} };
    const host = document.createElement("div");
    sceneRows(p, { say() {}, api: { media: async () => ({ media: [] }) }, pipeline: { slots: () => slots } }).flat(9).filter(Boolean).forEach((r) => host.appendChild(r.node));
    return /References go before the (.*?): the prompt enhancer is shown only the references/.exec(host.textContent)?.[1];
  };
  assert.equal(said({ first_frame: "f", references: ["pic"] }, video), "First frame");
  assert.equal(said({ first_frame: "f", last_frame: "l", references: [] }, video, { pic: 1 }), "First frame and Last frame", "a reference pinned to every scene counts");
  assert.equal(said({ first_frame: "f", references: [] }, video), undefined);
  assert.equal(said({ references: ["pic"] }, video), undefined);
  assert.equal(said({ first_frame: "f", references: ["snd"] }, video), undefined, "a sound is no picture");
  assert.equal(said({ first_frame: "f", references: ["pic"] }, roles("assets.first_frame")), undefined, "this model takes no references");
});

test("the tour opens the Scene tab, where its first step points", () => {
  let fire;
  const doc = { id: "P", frame_rate: 25, num_frames_per_scene: 49, scenes: [{ id: "a", text: "words" }], scene_renders: {} };
  const p = { project: doc, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a", setText: () => {}, setScene: () => {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {} } });
  const prompt = () => [...host.querySelectorAll("textarea")].some((t) => t.value === "words");
  [...host.querySelectorAll("button")].find((b) => b.textContent.trim() === "Project").click();
  assert.ok(!prompt());
  fire("tour.start");
  assert.ok(prompt());
  assert.equal(host.querySelector("[aria-checked=true], [aria-pressed=true]").textContent.trim(), "Scene");
});

test("a reference pinned for every scene is named on the Scene tab, and an emptied project name shows the one that stays", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "pin", name: "hero.png", kind: "image" }, { id: "own", name: "lamp.png", kind: "image" }]);
  let fire;
  const doc = { id: "P", name: "Harbour", frame_rate: 24, num_frames_per_scene: 48, fixed_references: { pin: 1 }, scenes: [{ id: "a", text: "x" }], scene_renders: {} };
  const p = { project: doc, video: {}, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a", setText() {}, setScene() {}, setField() {}, setVideo() {}, rename() {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {}, pipeline: { slots: () => [{ id: "r", roles: [{ at: "assets.reference_1", input: "media_id" }], inputs: {} }] } } });
  assert.match(host.textContent, /hero\.png \(pinned\)/);
  assert.match(host.textContent, /Pictures1 set/);
  assert.match(host.querySelector('[aria-label="Clear references"]').title, /unpin it/);
  doc.scenes[0].references = ["own", "pin"]; fire("change");
  assert.match(host.textContent, /hero\.png \(pinned\), lamp\.png/);
  assert.match(host.textContent, /Pictures2 set/);
  [...host.querySelectorAll("[role=radio]")].find((b) => b.textContent === "Project").click();
  const name = host.querySelector('[aria-label="Project name"]');
  name.value = ""; name.dispatchEvent(new window.Event("blur")); name.dispatchEvent(new window.Event("change"));
  assert.equal(name.value, "Harbour");
  host.remove();
});

test("typing in Prefix of this scene keeps its box, so the caret and the suggestions stay", () => {
  let fire;
  const doc = { id: "P", frame_rate: 24, num_frames_per_scene: 48, scenes: [{ id: "a", text: "x", anchor: "a fox" }], scene_renders: {} };
  const p = { project: doc, video: {}, get scenes() { return doc.scenes; }, get selected() { return doc.scenes[0]; }, selectedId: "a", setText() {}, setScene(id, k, v) { doc.scenes[0][k] = v; fire("change"); }, setField() {}, setVideo() {}, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { dom: createDom(), project: p, on: (fn) => { fire = fn; return () => {}; }, api: {}, say: () => {}, pipeline: { slots: () => [] } } });
  const box = () => host.querySelector('textarea[aria-label="Prefix of this scene"]'), first = box();
  first.focus(); first.value = "a fox run"; first.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(doc.scenes[0].anchor, "a fox run");
  assert.equal(box(), first);
  first.blur();
  p.setScene("a", "anchor", null);
  assert.equal(box().disabled, true, "switched off: drawn again");
  host.remove();
});

test("the Scene tab holds the choice of how a first or last frame takes the clip's shape", async () => {
  const { sceneRows } = await import("./scene.js");
  const sc = { id: "a", text: "" }, project = { id: "P", frame_rate: 24, num_frames_per_scene: 49, scenes: [sc], scene_renders: {}, editor_settings: { "fold_scene-pictures": true } };
  const p = { project, scenes: project.scenes, selected: sc, pref: (_k, d) => d, setPref() {}, setScene() {}, setText() {}, edit() {} };
  const saved = [];
  let last;
  const slots = [{ id: "src", roles: [{ at: "assets.source_image", input: "media_id" }], inputs: { media_id: "", fit: "pad" } },
    { id: "ff", roles: [{ at: "assets.first_frame", input: "media_id" }], inputs: { media_id: "" } }];
  const shown = (list) => {
    const host = last = document.createElement("div");
    host.append(...sceneRows(p, { pipeline: { slots: () => list, save: (v) => saved.push(v) }, project: p, api: {}, say: () => {} }).map((x) => x.node || x).filter((n) => n && n.nodeType));
    return host.querySelector('select[aria-label="Frame shape"]');
  };
  const box = shown(slots);
  assert.equal(box.value, "pad");
  box.value = "stretch"; box.dispatchEvent(new Event("change", { bubbles: true }));
  assert.deepEqual(saved, [{ inputs: { src: { fit: "stretch" } } }]);
  slots[0].inputs.fit = "crop";
  shown(slots);
  const keep = [...last.querySelectorAll("select")].find((n) => n.getAttribute("aria-label") === "Crop keeps");
  assert.equal(keep.value, "center");
  keep.value = "top"; keep.dispatchEvent(new Event("change", { bubbles: true }));
  assert.deepEqual(saved.at(-1), { inputs: { src: { align: "top" } } });
  assert.equal(shown([slots[0]]), null);          // a model that takes no first or last frame has nothing to shape
});
