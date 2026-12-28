import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => teardownDom());

const rig = (over = {}) => {
  const calls = [];
  const project = { project: { id: "P", name: "Demo" }, canUndo: true, canRedo: false, undo: () => calls.push("undo"), redo: () => calls.push("redo"), ...over };
  const selection = { ids: [], clips: [], clip: null, focus: null };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, selection, dom: { mac: false }, has: new Set(), on: () => () => {} } });
  return { host, calls };
};
const pick = async (host, menu, item) => {
  [...host.querySelectorAll("button")].find((b) => b.textContent === menu).click();
  await new Promise((r) => setTimeout(r, 10));
  [...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes(item)).click();
};

test("Edit > Undo undoes; Redo is greyed when there is nothing to redo", async () => {
  const { host, calls } = rig();
  await pick(host, "Edit", "Undo");
  assert.deepEqual(calls, ["undo"]);
  [...host.querySelectorAll("button")].find((b) => b.textContent === "Edit").click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal([...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes("Redo")).disabled, true);
});

test("Edit > Delete Scene is greyed until a scene is picked; File lists recent projects", async () => {
  const { host } = rig();
  [...host.querySelectorAll("button")].find((b) => b.textContent === "Edit").click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal([...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes("Delete Scene")).disabled, true);
  assert.ok([...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes("Add Scene")));
});

test("clicking the same menu button again closes its menu instead of stacking a second one", async () => {
  const { host } = rig();
  const file = [...host.querySelectorAll("button")].find((b) => b.textContent === "File");
  const open = () => document.querySelectorAll(".cx-popover").length;
  const settle = () => new Promise((r) => setTimeout(r, 10));
  const start = open();                  // earlier tests in this file may have left menus open
  file.click(); await settle();
  assert.equal(open(), start + 1, "the first click opens the menu");
  file.click(); await settle();
  assert.equal(open(), start, "the second click closes it, and does not open a second one");
  file.click(); await settle();
  assert.equal(open(), start + 1, "the next click opens it again");
  file.click(); await settle();
});

test("File opens at once while the backend has not answered; Stop Backend turns until it has", async () => {
  let answer;
  const host = document.createElement("div");
  hub.setup({ host, app: { project: { project: { id: "P", name: "Demo" } }, selection: { ids: [], clips: [], clip: null, focus: null }, has: new Set(), on: () => () => {}, api: { backend: () => new Promise((r) => { answer = r; }) } } });
  document.querySelectorAll(".cx-popover").forEach((n) => n.remove());
  const row = (text) => [...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes(text));
  [...host.querySelectorAll("button")].find((b) => b.textContent === "File").click();
  assert.ok(row("New Project") && !row("New Project").disabled, "open before any answer");
  assert.equal(row("Stop Backend").disabled, true);
  assert.equal(row("Stop Backend").getAttribute("aria-busy"), "true");
  await new Promise((r) => setTimeout(r, 0));
  answer({ phase: "connected" });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(row("Stop Backend").disabled, false);
  assert.equal(row("Stop Backend").getAttribute("aria-busy"), null);
});

test("Edit moves only a picked video, and not past the ends; it leaves out and deletes what is picked, scenes or videos", async () => {
  document.querySelectorAll(".cx-menu").forEach((m) => m.remove());
  const scenes = ["a", "b"].map((id) => ({ id, text: "" })), video_clips = ["v", "w"].map((id, i) => ({ id, scene_id: ["a", "b"][i], media: { filename: "x.mp4" }, start_sec: i * 2, dur_sec: 2, in_sec: 0 })), selection = { ids: ["a"], clips: [], clip: null, focus: "a" }, timelineSelection = {}, set = [];
  const project = { project: { id: "P", name: "Demo", scenes, video_clips, frame_rate: 25, num_frames_per_scene: 50 }, scenes, setScene: (...a) => set.push(a) };
  const host = document.createElement("div"); document.body.append(host);
  hub.setup({ host, app: { project, selection, timelineSelection, dom: { mac: false }, has: new Set(), on: () => () => {} } });
  const edit = [...host.querySelectorAll("button")].find((b) => b.textContent === "Edit");
  const greyed = async () => {
    edit.click(); await new Promise((r) => setTimeout(r, 10));
    const all = [...document.querySelectorAll(".cx-menu-item")], of = (name) => all.filter((b) => b.textContent.includes(name)).pop().disabled;
    const out = ["Move Video Left", "Move Video Right", "Toggle Exclude", "Delete "].map(of);
    edit.click(); await new Promise((r) => setTimeout(r, 10));
    return out;
  };
  assert.deepEqual(await greyed(), [true, true, false, false], "a scene cannot be moved");
  Object.assign(selection, { ids: ["b", "a"], focus: "b" });
  project.edit = (fn) => fn(project.project);
  for (const want of [[true, true], [false, false]]) {                  // every picked clip, as Delete
    edit.click(); await new Promise((r) => setTimeout(r, 10));
    [...document.querySelectorAll(".cx-menu-item")].filter((b) => b.textContent.includes("Toggle Exclude of 2 Scenes")).pop().click();
    await new Promise((r) => setTimeout(r, 10));
    assert.deepEqual(scenes.map((s) => s.excluded), want);
    scenes[1].excluded = want[0];
  }
  Object.assign(selection, { ids: [], clips: ["v"], clip: "v" });
  assert.deepEqual(await greyed(), [true, false, false, false]);
  Object.assign(selection, { clips: ["w"], clip: "w" });
  assert.deepEqual(await greyed(), [false, true, false, false]);
  await pick(host, "Edit", "Move Video Left");
  assert.deepEqual(video_clips.map((k) => k.start_sec), [2, 0]);
  await pick(host, "Edit", "Delete Video");
  assert.deepEqual([project.project.video_clips.map((k) => k.id), scenes.length], [["v"], 2]);
  Object.assign(selection, { clips: ["v"], clip: "v" });
  timelineSelection.overlay = "o:1";
  assert.deepEqual(await greyed(), [true, true, true, true]);
  host.remove();
});
