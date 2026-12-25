import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { createPlayhead } from "../../shell/playhead.js";

let c, preview, timeline;
test.before(async () => { setupDom(); ({ composer: c } = await import("../../composer/composer.js")); preview = (await import("./index.js")).default; timeline = await import("../timeline/index.js"); });
test.after(() => teardownDom());

const project = { id: "p", frame_rate: 25, num_frames_per_scene: 250, scenes: [{ id: "a", text: "x" }], scene_renders: { a: { media: { filename: "a.mp4", subfolder: "", type: "output" } } } };
function makeApp() {
  const heard = new Set();
  return { project: { project, edit: () => {} }, playhead: createPlayhead(), selection: { ids: [], focus: null }, api: {}, monitor: {}, timelineSelection: {}, on: (fn) => { heard.add(fn); return () => heard.delete(fn); }, say: (what) => heard.forEach((fn) => fn(what)) };
}

test("the monitor reads the video ahead, moves the playhead with each new picture and never pulls a playing video back", () => {
  const Video = window.HTMLVideoElement.prototype, frames = [];
  Video.requestVideoFrameCallback = function each(fn) { frames.push(fn); };
  const host = document.createElement("div"), app = makeApp(); document.body.append(host);
  const stop = preview.setup({ host, app });
  try {
    const v = host.querySelector("video"); let at = 0, paused = true; const seeks = [];
    Object.defineProperties(v, { currentTime: { configurable: true, get: () => at, set: (s) => { seeks.push(s); at = s; } }, paused: { configurable: true, get: () => paused }, play: { value: () => { paused = false; return Promise.resolve(); } }, pause: { value: () => { paused = true; } } });
    assert.equal(v.getAttribute("preload"), "auto");
    app.say("play.start"); at = 0.5; frames.pop()();
    assert.equal(app.playhead.at, 0.5, "a new picture moved the playhead");
    at = 1.2; app.say("saved");               // the page was busy: the playhead is 0.7 s behind the video when something else is said
    assert.deepEqual(seeks, []);
    assert.equal(app.playhead.at, 1.2);
    app.playhead.set(4);                      // a person moves it: the video follows
    assert.deepEqual(seeks, [4]);
  } finally { stop(); delete Video.requestVideoFrameCallback; host.remove(); }
});

test("while a video plays the timeline's buttons are left alone and only the time changes", () => {
  const host = document.createElement("div"), app = makeApp(); document.body.append(host);
  const tools = Object.values(timeline).flat().find((f) => f && f.id === "timeline-tools") || timeline.tools;
  const stop = tools.setup({ host, app });
  const row = [...host.children];
  for (const n of row) n.replaceWith = () => { throw new Error("a button was put in again"); };
  try {
    for (let i = 1; i <= 50; i++) { app.playhead.set(i * 0.04); }
    assert.deepEqual([...host.children], row);
    assert.match(host.textContent, /00:02 \/ 00:10/);
  } finally { stop(); host.remove(); }
});

test("the playhead line moves without being laid out again", () => {
  const stage = c.timeline.stage({ pxPerSecond: 100, lanes: [{ id: "v", label: "Video", kind: "video", clips: [{ id: "a", start: 0, dur: 5 }] }] });
  stage.setPlayhead(1.234);
  const head = stage.node.querySelector(".cx-nle-playhead");
  assert.equal(head.style.transform, "translateX(123.5px)");
  assert.equal(head.style.insetInlineStart || "", "");
  stage.destroy();
});

test("two clips of one render play on in the same video, and a trimmed clip ends before the next picture of its file", async () => {
  const Video = window.HTMLVideoElement.prototype, frames = [];
  Video.requestVideoFrameCallback = function each(fn) { frames.push(fn); };
  const host = document.createElement("div"), app = makeApp(); document.body.append(host);
  const media = { filename: "a.mp4", subfolder: "", type: "output" };
  app.project.project = { id: "p", frame_rate: 25, num_frames_per_scene: 50, scenes: [{ id: "a", text: "x" }, { id: "b", text: "x", source_in: 2 }, { id: "c", text: "x", source_in: 7 }], scene_renders: { a: { media }, b: { media }, c: { media } } };
  const stop = preview.setup({ host, app });
  try {
    const v = host.querySelector("video"); let at = 0, paused = true; const seeks = [];
    Object.defineProperties(v, { currentTime: { configurable: true, get: () => at, set: (s) => { seeks.push(s); at = s; } }, paused: { configurable: true, get: () => paused }, play: { value: () => { paused = false; return Promise.resolve(); } }, pause: { value: () => { paused = true; } } });
    app.say("play.start");
    at = 1.965; frames.pop()(0, { mediaTime: 1.96 });          // the last picture of the first clip
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(app.playhead.at, 2);
    assert.equal(host.querySelector("video"), v, "the same video plays on");
    assert.deepEqual(seeks, [], "the second clip goes on where the first one ends");
    at = 1.99; frames.pop()(0, { mediaTime: 1.96 });
    assert.equal(app.playhead.at, 2, "never back into the clip before");
    at = 3.965; frames.pop()(0, { mediaTime: 3.96 });
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(app.playhead.at, 4);
    assert.deepEqual(seeks, [7], "the third one starts elsewhere in the file");
  } finally { stop(); delete Video.requestVideoFrameCallback; host.remove(); }
});

test("no layer of the page is mixed with what lies under it: that makes the browser draw the whole window again for every picture of a video", () => {
  const root = fileURLToPath(new URL("../../", import.meta.url));
  const sheets = readdirSync(root, { recursive: true }).filter((f) => f.endsWith(".css"));
  assert.ok(sheets.length > 10);
  assert.deepEqual(sheets.filter((f) => /mix-blend-mode/.test(readFileSync(root + f, "utf8"))), []);
});

test("a clip without a video of its own is played through, not jumped over", () => {
  const Video = window.HTMLVideoElement.prototype, frames = [];
  Video.requestVideoFrameCallback = function each(fn) { frames.push(fn); };
  const host = document.createElement("div"), app = makeApp(); document.body.append(host);
  app.project.project = { ...project, num_frames_per_scene: 50, scenes: [{ id: "a", text: "x" }, { id: "b", text: "not made yet" }, { id: "c", text: "y" }] };
  const stop = preview.setup({ host, app });
  try {
    const v = host.querySelector("video"); let at = 0, paused = true;
    Object.defineProperties(v, { currentTime: { configurable: true, get: () => at, set: (s) => { at = s; } }, paused: { configurable: true, get: () => paused }, play: { value: () => { paused = false; return Promise.resolve(); } }, pause: { value: () => { paused = true; } } });
    app.say("play.start"); at = 1.99; frames.pop()();
    assert.equal(app.playhead.at, 2, "the second clip starts at its own beginning");
  } finally { stop(); delete Video.requestVideoFrameCallback; host.remove(); }
});

test("a bin video this browser cannot show is played from the app's copy, on the timeline and when looked at from the bin", async () => {
  const peek = (await import("./peek.js")).default, copy = (id) => `/fun/api/m/render/result?bin=${id}&play=1`;
  const app = makeApp(); app.keys = { bind: () => () => {} };
  app.project = { project: { ...project, scenes: [{ id: "a", source: { type: "video", media_ref: "avi1" } }, { id: "b", source: { type: "video", media_ref: "ok1" } }] }, edit: () => {} };
  const host = document.createElement("div"), over = document.createElement("div"); document.body.append(host, over);
  const stop = preview.setup({ host, app }), stopPeek = peek.setup({ host: over, app });
  try {
    const src = (at) => at.querySelector("video").getAttribute("src").split("#")[0];
    assert.equal(src(host), "/fun/api/media/avi1/file");
    host.querySelector("video").dispatchEvent(new window.Event("error"));
    assert.equal(src(host), copy("avi1"));
    assert.ok([...host.querySelectorAll("button")].some((b) => b.textContent === "Preparing preview…" && !b.hidden), "it says that the picture is on its way");
    host.querySelector("video").dispatchEvent(new window.Event("loadeddata"));
    assert.ok(![...host.querySelectorAll("button")].some((b) => b.textContent.includes("preview") && !b.hidden));

    app.mediaPeek = { item: { id: "avi2", kind: "video" } }; app.say("media.peek");
    assert.equal(src(over), "/fun/api/media/avi2/file");
    over.querySelector("video").dispatchEvent(new window.Event("loadedmetadata"));          // only its sound could be read: no picture size
    assert.equal(src(over), copy("avi2"));
    over.querySelector("video").dispatchEvent(new window.Event("error"));
    assert.equal(src(over), copy("avi2"), "the copy is asked for once");
  } finally { stop(); stopPeek(); host.remove(); over.remove(); }
});
