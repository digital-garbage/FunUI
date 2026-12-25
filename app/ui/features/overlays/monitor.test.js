import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub, sizingClip, sizes;
test.before(async () => { setupDom(); ({ default: hub, sizingClip } = await import("./monitor.js")); ({ sizes } = await import("../../shell/bin.js")); });
test.after(() => teardownDom());

const file = (filename) => ({ media: { filename, subfolder: "", type: "temp" } });
const project = (extra = {}) => ({ id: "P", width: 768, height: 512, frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a" }, { id: "b" }], scene_renders: { a: file("a.mp4"), b: file("b.mp4") },
  overlay_tracks: [{ id: "t", kind: "text", text: "Hi", x: 0.1, y: 0.1, start_sec: 0, duration_sec: 9, font_size: 40 }], ...extra });

test("the render's size comes from the first clip, the chosen one, or the project", () => {
  assert.equal(sizingClip(project()).scene_id, "a");
  assert.equal(sizingClip(project({ export_size_from: "b" })).scene_id, "b");
  assert.equal(sizingClip(project({ export_size_from: "gone" })).scene_id, "a");
  assert.equal(sizingClip(project({ export_size_from: "project" })), null);
  assert.equal(sizingClip(project({ scene_renders: {} })), null);
});

/** The monitor, 800 x 400 on screen, with the stage's box after the clip's shape is known. */
async function boxOf(open, shape) {
  const asked = [], monitor = document.createElement("div"), picture = document.createElement("div");
  for (const n of [monitor, picture]) n.getBoundingClientRect = () => ({ left: 0, top: 0, width: 800, height: 400 });
  monitor.append(picture); document.body.append(monitor);
  const stop = hub.setup({ host: monitor, app: { project: { project: open, edit() {} }, playhead: { at: 1, on: () => () => {} }, on: () => () => {}, dom: { shape: async (src) => { asked.push(src); return shape; } } } });
  await new Promise((r) => setTimeout(r, 5));
  const { width, height } = monitor.querySelector(".cx-stage").style, font = monitor.querySelector(".cx-stage-item").style.fontSize;
  stop(); monitor.remove();
  return { asked, box: [Math.round(parseFloat(width)), Math.round(parseFloat(height))], font: Math.round(parseFloat(font)) };
}

test("overlays are laid out on the shape of the clip the render is sized by, not the project's", async () => {
  const tall = await boxOf(project(), [384, 640]);
  assert.deepEqual(tall.box, [240, 400]);
  assert.equal(tall.font, Math.round(40 * 240 / 768), "a size is a share of the width, as in the render");
  assert.equal(tall.asked.length, 1);
  assert.deepEqual((await boxOf(project({ export_size_from: "project" }), [384, 640])).box, [600, 400]);
  const unread = project({ scene_renders: { a: { media: { filename: "unread.mp4", type: "output" }, durationSec: 4 } } });
  assert.deepEqual((await boxOf(unread, null)).box, [600, 400], "a clip that cannot be read leaves the project's shape");
});

test("a clip from the media bin gives the shape the bin knows", async () => {
  sizes.set("m1", [640, 640]);
  const open = project({ scenes: [{ id: "a", source: { type: "video", media_ref: "m1" }, source_dur: 4 }], scene_renders: {} });
  assert.deepEqual((await boxOf(open, null)).box, [400, 400]);
});

test("a render sized by the project has the shape the project generates at", async () => {
  const { frameOf } = await import("./monitor.js");
  const slots = [{ inputs: {}, roles: [{ at: "project.video", input: "width" }, { at: "project.video", input: "height" }] }];
  assert.deepEqual(frameOf(project({ export_size_from: "project", video: { width: 512, height: 1024 } }), null, null, slots), [768, 1536]);
});

test("a switch in the overlay window makes what it controls live or greyed at once", async () => {
  const { openDialog } = await import("./dialog.js");
  const win = openDialog({ kind: "text", onSave() {} });
  const field = (name) => document.querySelector(`[aria-label="${name}"]`);
  assert.deepEqual(["Shadow colour hex value", "Box colour hex value", "Box opacity", "Outline colour hex value"].map((n) => field(n).disabled), [true, true, true, true]);
  const shadow = [...document.querySelectorAll(".cx-toggle-row")].find((r) => r.textContent.startsWith("Shadow")).querySelector("input");
  shadow.checked = true; shadow.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.deepEqual(["Shadow colour hex value", "Box colour hex value"].map((n) => field(n).disabled), [false, true]);
  win.close("cancel");
});

test("of two titles one after another only the second is shown where they meet, and the last one stays at the very end", () => {
  const open = project({ scenes: [{ id: "a", source: { type: "video", media_ref: "m1" }, source_dur: 4 }], scene_renders: {},
    overlay_tracks: [{ id: "o1", kind: "text", text: "one", start_sec: 0, duration_sec: 2 }, { id: "o2", kind: "text", text: "two", start_sec: 2, duration_sec: 2 }] });
  sizes.set("m1", [640, 640]);
  const shown = (at) => {
    const monitor = document.createElement("div"), picture = document.createElement("div");
    for (const n of [monitor, picture]) n.getBoundingClientRect = () => ({ left: 0, top: 0, width: 800, height: 400 });
    monitor.append(picture); document.body.append(monitor);
    const stop = hub.setup({ host: monitor, app: { project: { project: open, edit() {} }, playhead: { at, on: () => () => {} }, on: () => () => {}, dom: { shape: async () => null } } });
    const said = [...monitor.querySelectorAll(".cx-stage-item")].map((n) => n.textContent.trim());
    stop(); monitor.remove();
    return said;
  };
  assert.deepEqual([1.9, 2, 3.9, 4].map(shown), [["one"], ["two"], ["two"], ["two"]]);
});
