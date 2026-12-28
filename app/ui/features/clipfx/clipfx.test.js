import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

const LIBRARY = { effects: [{ id: "zoom_in", name: "Zoom in", description: "A push." }, { id: "blur", name: "Blur", param: { label: "Strength", default: 0.3, min: 0, max: 1, step: 0.05 } }],
  video_transitions: [["crossfade", "Crossfade"], ["wipeleft", "Wipe left"]].map(([id, name]) => ({ id, name, type: id, param: { label: "Frames", default: 16, min: 1, max: 120, step: 1 } })) };
const wait = () => new Promise((r) => setTimeout(r, 0));

test("the Effect and Transition windows open with what the clip has, and need a clip shown as picked", async () => {
  setupDom();
  try {
    const { default: feature } = await import("./index.js");
    const scene = { id: "a", start_sec: 0, dur_sec: 2, in_sec: 0, video_transition: "wipeleft", transition_frames: 40, effects: { blur: 0.8, zoom: "in" } };
    const open = { id: "p", scenes: [], video_clips: [scene, { id: "b", start_sec: 2, dur_sec: 2, in_sec: 0 }] };
    const app = { project: { project: open, edit: (fn) => fn(open) }, selection: { ids: [], clips: ["a"], clip: "a" }, timelineSelection: {}, api: { renderLibrary: async () => LIBRARY }, addMenu: [], clipTags: [], sceneSections: [] };
    const off = feature.setup({ host: document.body, app }), items = () => Object.fromEntries(app.addMenu[0].items().map((i) => [i.id, i]));
    const apply = async (id, choose) => {
      items()[id].run(); await wait();
      const win = [...document.querySelectorAll("[role=dialog]")].pop(), number = () => win.querySelector("input:not([type=hidden])");
      if (choose) { const s = win.querySelector("select"); s.value = choose; s.dispatchEvent(new window.Event("change", { bubbles: true })); await wait(); }
      const shown = [win.querySelector("select").value, number() && Number(number().value)];
      [...win.querySelectorAll("button")].find((b) => b.textContent === "Apply").click(); await wait();
      return shown;
    };
    assert.deepEqual(await apply("tr"), ["wipeleft", 40]);
    assert.deepEqual([scene.video_transition, scene.transition_frames], ["wipeleft", 40], "Apply alone changes nothing");
    assert.deepEqual(await apply("tr", "crossfade"), ["crossfade", 40]);
    assert.deepEqual(await apply("fx", "blur"), ["blur", 0.8]);
    assert.equal(scene.effects.blur, 0.8);
    await apply("fx", "zoom_in");
    assert.deepEqual(scene.effects, { blur: 0.8 });
    app.timelineSelection.audio = "t:1";
    assert.deepEqual(Object.values(items()).map((i) => [i.disabled, i.title]), Array(4).fill([true, "Pick a video on Video 1 first."]));
    app.timelineSelection.audio = null; app.selection.clip = null;
    assert.ok(Object.values(items()).every((i) => i.disabled), "nothing is shown as picked");
    off();
  } finally { teardownDom(); }
});
