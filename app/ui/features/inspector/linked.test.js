import test from "node:test";
import assert from "node:assert/strict";
import { linked } from "./project.js";

const seconds = { sync: { with: "tail_frames", per_second: true } }, frames = { sync: { with: "tail_seconds", per_second: false } };

test("seconds and frames follow each other at the generation rate", () => {
  assert.equal(linked(seconds, 2, 25), 50);
  assert.equal(linked(seconds, 2, 24), 48);
  assert.equal(linked(frames, 48, 24), 2);
  assert.equal(linked(frames, 37, 25), 1.48);
  assert.equal(linked(seconds, 0.01, 25), 1);          // never less than one frame
  assert.equal(linked(seconds, "x", 25), null);
  assert.equal(linked({}, 2, 25), null);
  assert.equal(linked(seconds, 2, undefined), 50);          // no rate known: 25
});

test("the Project tab counts them at the rate the model makes, not the project's", async () => {
  const { setupDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  const { projectRows } = await import("./project.js");
  const set = [], decl = { id: "continuity", title: "Continuity", settings: { tail_video: { type: "bool", label: "Video", home: "project" },
    tail_seconds: { type: "float", ui: "number", label: "Carry-over length (seconds)", home: "project", ...seconds }, tail_frames: { type: "int", ui: "number", label: "Carry-over length (frames)", home: "project", ...frames } } };
  const slots = [{ id: "len", roles: [{ at: "project.video", input: "length", drives: "frames", fps: 24 }], inputs: { length: 97 } }];
  const pipeline = { slots: () => slots, activeModules: () => [decl], useful: () => true, currentValues: () => ({ continuity: { tail_video: true, tail_seconds: 1, tail_frames: 24 } }), setModuleValue: (...v) => set.push(v) };
  const project = { id: "P", frame_rate: 30, num_frames_per_scene: 97, scenes: [], video: {} };
  const p = { project, scenes: [], pref: (_k, d) => d, setPref() {} };
  const host = document.createElement("div");
  host.append(...projectRows(p, slots, {}, { pipeline, project: p }).map((x) => x.node || x).filter((n) => n && n.nodeType));
  document.body.append(host);
  const box = [...host.querySelectorAll("input")].find((n) => /seconds/.test(n.getAttribute("aria-label") || ""));
  box.value = "2"; box.dispatchEvent(new Event("input", { bubbles: true })); box.dispatchEvent(new Event("change", { bubbles: true }));
  assert.deepEqual(set.at(-1), ["continuity", "tail_frames", 48]);
});
