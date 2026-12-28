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
  assert.deepEqual(doc.video_clips.map((k) => [k.media_ref, k.start_sec, k.dur_sec]), [["v2", 0, 2], ["v1", 2, 2]]);
  stop();
});

function drop(clipId, item, lane = "scene") {
  document.body.innerHTML = `<div class="cx-nle-lane cx-nle-lane-${lane}"><div class="cx-nle-clip" data-id="a"></div></div>`;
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
  drop(null, { id: "m1", kind: "audio" }, "video");
  await wait();
  assert.deepEqual([doc.audio_tracks.map((t) => [t.media_ref, t.start_sec]), doc.video_clips], [[["m1", 3]], undefined]);
  media.pop();
  stop();
});

test("what was dropped or picked does not land in a project opened meanwhile, nor beside a clip removed meanwhile", async () => {
  const other = { id: "Q", frame_rate: 24, scenes: [{ id: "z", text: "" }] };
  for (const [target, item, lane] of [["a", { id: "p1", kind: "image" }], [null, { id: "p1", kind: "image" }], [null, { id: "v1", kind: "video" }, "video"]]) {
    const { doc, app, stop } = stand([]);
    app.project.edit = (fn) => fn(app.project.project);
    drop(target, item, lane);
    app.project.project = other;
    await wait();
    assert.deepEqual([doc.scenes.length, other.scenes.length, doc.video_clips, other.video_clips], [1, 1, undefined, undefined]);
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
  assert.deepEqual([other.scenes.length, other.video_clips], [1, undefined]);
  stop();
});

test("a video the browser cannot read gets its length from the app", async () => {
  const { doc, app, stop } = stand([]);
  app.dom.length = async () => null;
  app.api.mediaSeconds = async (id) => ({ seconds: id === "v1" ? 3 : null });
  drop(null, { id: "v1", kind: "video" }, "video");
  await wait();
  assert.deepEqual([doc.video_clips[0].dur_sec, doc.video_clips[0].file_sec], [3, 3]);
  stop();
});

test("a video dropped on Video 1 replaces what it covers; on a divider the videos after it make room; each row says what it does not take", async () => {
  const clip = (id, start_sec) => ({ id, start_sec, dur_sec: 4, in_sec: 0, file_sec: 4, media: { filename: `${id}.mp4` }, effects: {} });
  const row = (doc) => [...doc.video_clips].sort((x, y) => x.start_sec - y.start_sec).map((k) => [k.media_ref || k.id, k.start_sec, k.dur_sec]);
  for (const [at, want] of [[5, [["a", 0, 4], ["b", 4, 1], ["v1", 5, 2], [undefined, 7, 1]]], [4.05, [["a", 0, 4], ["v1", 4, 2], ["b", 6, 4]]], [7.95, [["a", 0, 4], ["b", 4, 4], ["v1", 8, 2]]]]) {
    const { doc, app, stop } = stand([]);
    doc.video_clips = [clip("a", 0), clip("b", 4)];
    app.timelineView = { timeAt: () => at, reach: () => 0.1, markInsert() {} };
    drop(null, { id: "v1", kind: "video" }, "video");
    await wait();
    const got = row(doc);
    want.forEach((w, i) => { if (w[0]) assert.equal(got[i][0], w[0]); assert.deepEqual(got[i].slice(1), w.slice(1)); });
    assert.equal(got.length, want.length);
    stop();
  }
  const { doc, stop } = stand([]);
  drop(null, { id: "p1", kind: "image" }, "video");
  await wait();
  assert.match(document.body.textContent, /Video 1 takes videos/);
  drop(null, { id: "v1", kind: "video" });
  await wait();
  assert.match(document.body.textContent, /Drop a video on Video 1/);
  assert.deepEqual([doc.scenes.length, doc.video_clips], [1, undefined]);
  stop();
});
