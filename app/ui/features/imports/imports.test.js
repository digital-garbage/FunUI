// Bringing pictures, videos and sounds from the media bin onto the timeline.
import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";

const dom = new JSDOM("<!doctype html><body></body>", { pretendToBeVisual: true, url: "http://localhost/" });
Object.assign(globalThis, { window: dom.window, document: dom.window.document, HTMLElement: dom.window.HTMLElement, Node: dom.window.Node, localStorage: dom.window.localStorage, requestAnimationFrame: (f) => setTimeout(f, 0) });

const { default: feature } = await import("./index.js");
const { MEDIA_DRAG } = await import("../../shell/dnd.js");
const wait = () => new Promise((r) => setTimeout(r, 20));
const media = [{ id: "p1", name: "fox.png", kind: "image" }, { id: "v1", name: "a.mp4", kind: "video" }, { id: "v2", name: "b.mp4", kind: "video" }];

function stand(slots) {
  const doc = { id: "P", frame_rate: 24, scenes: [{ id: "a", text: "x" }] };
  const app = { addMenu: [], playhead: { at: 0 }, api: { media: async () => ({ media }) }, dom: { length: async () => 2 }, pipeline: { slots: () => slots },
    project: { project: doc, get scenes() { return doc.scenes; }, select() {}, edit: (fn) => fn(doc) } };
  return { doc, app, stop: feature.setup({ host: document.createElement("div"), app }) };
}

test("several videos picked together are all added, in the order they were picked", async () => {
  const { doc, app, stop } = stand([]);
  app.addMenu[0].items()[0].run();
  await wait();
  const cells = () => document.querySelectorAll(".cx-modal .cx-cell"), add = [...document.querySelectorAll(".cx-modal button")].find((b) => b.textContent === "Add");
  assert.equal(cells().length, 2, "videos only, each with its picture");
  cells()[1].click(); cells()[0].click();
  add.click();
  await wait();
  assert.deepEqual(doc.scenes.slice(1).map((s) => s.source.media_ref), ["v2", "v1"]);
  stop();
});

function drop(clipId, item) {
  document.body.innerHTML = '<div class="cx-nle-lane cx-nle-lane-video"><div class="cx-nle-clip" data-id="a"></div></div>';
  const e = new window.Event("drop", { bubbles: true, cancelable: true });
  e.dataTransfer = { types: [MEDIA_DRAG], getData: () => JSON.stringify(item) };
  document.querySelector(clipId ? ".cx-nle-clip" : ".cx-nle-lane").dispatchEvent(e);
}

test("a picture dropped on a scene is its first frame where the model takes one, and says so when it does not", async () => {
  for (const [slots, first, says] of [[[{ roles: [{ at: "assets.first_frame" }] }], "p1", /first frame and aspect ratio source/], [[], undefined, /takes no first frame/]]) {
    const { doc, stop } = stand(slots);
    drop("a", { id: "p1", kind: "image" });
    await wait();
    assert.deepEqual([doc.scenes[0].source_image, doc.scenes[0].first_frame], ["p1", first]);
    assert.match(document.body.textContent, says);
    drop(null, { id: "p1", kind: "image" });
    await wait();
    assert.deepEqual([doc.scenes[1].source_image, doc.scenes[1].first_frame || undefined], ["p1", first]);
    stop();
  }
});

test("a sound dropped on the video track gets a track of its own, where it was dropped", async () => {
  media.push({ id: "m1", name: "song.mp3", kind: "audio" });
  const { doc, app, stop } = stand([]);
  app.playhead.at = 3;
  drop(null, { id: "m1", kind: "audio" });
  await wait();
  assert.deepEqual([doc.audio_tracks.map((t) => [t.media_ref, t.start_sec]), doc.scenes.length], [[["m1", 3]], 1]);
  media.pop();
  stop();
});

test("what was dropped or picked does not land in a project opened meanwhile, nor beside a clip removed meanwhile", async () => {
  const other = { id: "Q", frame_rate: 24, scenes: [{ id: "z", text: "" }] };
  for (const [target, item] of [["a", { id: "p1", kind: "image" }], [null, { id: "p1", kind: "image" }], [null, { id: "v1", kind: "video" }]]) {
    const { doc, app, stop } = stand([]);
    app.project.edit = (fn) => fn(app.project.project);
    drop(target, item);
    app.project.project = other;
    await wait();
    assert.deepEqual([doc.scenes.length, other.scenes.length], [1, 1]);
    stop();
  }
  const { doc, stop } = stand([]);
  drop("a", { id: "p1", kind: "image" });
  doc.scenes.length = 0;
  await wait();
  assert.equal(doc.scenes.length, 0);
  stop();
});

test("files picked together all stay in the project they were picked for", async () => {
  const other = { id: "Q", frame_rate: 24, scenes: [{ id: "z", text: "" }] };
  document.body.innerHTML = "";
  const { app, stop } = stand([]);
  app.project.edit = (fn) => fn(app.project.project);
  app.addMenu[0].items()[0].run();
  await wait();
  const boxes = [...document.querySelectorAll('.cx-modal input[type="checkbox"]')], add = [...document.querySelectorAll(".cx-modal button")].find((b) => b.textContent === "Add");
  boxes.forEach((b) => b.click());
  add.click();
  app.project.project = other;
  await wait();
  assert.equal(other.scenes.length, 1);
  stop();
});

test("a video the browser cannot read gets its length from the app", async () => {
  const { doc, app, stop } = stand([]);
  app.dom.length = async () => null;
  app.api.mediaSeconds = async (id) => ({ seconds: id === "v1" ? 3 : null });
  drop(null, { id: "v1", kind: "video" });
  await wait();
  assert.equal(doc.scenes[1].source_dur, 3);
  stop();
});
