import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { matchesText } from "./find.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => teardownDom());
test.beforeEach(() => document.querySelectorAll(".cx-popover, .cx-toast, .cx-backdrop").forEach((n) => n.remove()));

const FILES = [
  { id: "m1", name: "rooftop at dusk.png", filename: "m1.png", kind: "image", tags: ["city", "night"] },
  { id: "m2", name: "harbour.mp4", filename: "m2.mp4", kind: "video", tags: ["city"] },
  { id: "m3", name: "song.wav", filename: "m3.wav", kind: "audio" },
  { id: "e1", name: "0123456789ab.mp4", filename: "e1.mp4", kind: "video", export: true, added: 1 },
  { id: "e2", name: "00000000000a.m4a", filename: "e2.m4a", kind: "audio", export: true, added: 2, tags: ["night"] },
];
const tick = (ms = 10) => new Promise((r) => setTimeout(r, ms));
async function bin(over = {}) {
  let list = structuredClone(FILES), hear;
  const doc = { scenes: [{ id: "s1" }] }, saved = [];
  const api = { media: async () => ({ media: list }), setMediaTags: async (id, tags) => { saved.push([id, tags]); list = list.map((m) => (m.id === id ? { ...m, tags } : m)); }, ...over };
  const host = document.createElement("div");
  document.body.replaceChildren(host);
  const stop = hub.setup({ host, app: { project: { selected: doc.scenes[0], project: doc, setScene() {}, edit: (fn) => fn(doc) }, api, mediaPeek: {}, say: () => {}, on: (cb) => { hear = cb; return () => {}; } } });
  await tick();
  const names = () => [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].map((x) => FILES.find((f) => x.textContent.includes(f.name)).id);
  const button = (t) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === t || b.getAttribute("aria-label") === t || b.title === t);
  const menu = (id) => { document.querySelectorAll(".cx-popover").forEach((n) => n.remove()); [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(FILES.find((f) => f.id === id).name)).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true })); };
  const row = (t) => [...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent === t);
  return { host, names, button, menu, row, saved, say: (w) => hear(w), stop };
}

test("finished work has a tab of its own, newest first, without the add tile", async () => {
  const b = await bin();
  assert.deepEqual(b.names(), ["m2", "m1", "m3"]);
  b.button("Exports").click();
  assert.deepEqual(b.names(), ["e2", "e1"]);
  assert.equal(b.host.querySelector(".cx-cell-add"), null);
  b.button("Audio").click();
  assert.deepEqual(b.names(), ["e2"], "the kind of file is chosen here too");
  b.button("Images").click();
  assert.match(b.host.textContent, /Nothing here matches\. 1 in Media\./);
});

test("an empty Exports tab says what comes there", async () => {
  const b = await bin({ media: async () => ({ media: [] }) });
  b.button("Exports").click();
  assert.match(b.host.textContent, /Finished renders, sounds and clips you save from the timeline are kept here/);
});

test("words are looked for in the name, the format and the tags, and every one must be there", () => {
  const m = FILES[0];
  for (const q of ["", "DUSK", "png", "roof night", "city png dusk"]) assert.ok(matchesText(m, q), q);
  for (const q of ["mp4", "dusk harbour", "dawn"]) assert.ok(!matchesText(m, q), q);
});

test("the search runs on Search or Enter, not while typing, and Clear shows everything again", async () => {
  const b = await bin(), open = b.button("Search the media bin");
  open.click();
  const field = document.querySelector(".cx-popover .cx-input");
  field.value = "city";
  field.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(b.names().length, 3, "typing changes nothing");
  b.button("Search").click();
  assert.deepEqual(b.names(), ["m2", "m1"]);
  assert.equal(open.getAttribute("aria-pressed"), "true", "the button shows that a search is on");
  field.value = "wav";
  field.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  assert.deepEqual(b.names(), ["m3"]);
  b.button("Clear").click();
  assert.deepEqual([b.names().length, field.value, open.getAttribute("aria-pressed")], [3, "", "false"]);
});

test("tags are added, removed and shown from the right-click menu", async () => {
  const b = await bin();
  b.menu("m1"); b.row("Tags").click();
  assert.equal(document.querySelector(".cx-menu-text").textContent, "Tags: city, night");
  b.row("Remove tag").click(); b.row("city").click();
  await tick();
  assert.deepEqual(b.saved.pop(), ["m1", ["night"]]);
  b.menu("m3"); b.row("Tags").click();
  assert.deepEqual([b.row("Remove tag").disabled, b.row("Show only media with same tags").disabled, document.querySelector(".cx-menu-text").textContent], [true, true, "Tags: none"]);
  b.row("Add tag…").click();
  document.querySelector(".cx-tags-input").value = "Night, calm";
  b.button("Add").click();
  await tick();
  assert.deepEqual(b.saved.pop(), ["m3", ["night", "calm"]], "written the way other files have it");
});

test("only files with all the chosen tags are shown; the list and the X change that", async () => {
  const b = await bin();
  b.menu("m1"); b.row("Tags").click(); b.row("Show only media with same tags").click();
  assert.deepEqual(b.names(), ["m1"], "harbour.mp4 has only one of the two");
  const looks = b.button("Sort and view");
  assert.equal(looks.getAttribute("aria-pressed"), "true");
  looks.click();
  b.button("2 tags ▾").click();
  const box = [...document.querySelectorAll(".cx-check-row")].find((r) => r.textContent.includes("night")).querySelector("input");
  box.checked = false; box.dispatchEvent(new window.Event("change"));
  assert.deepEqual(b.names(), ["m2", "m1"]);
  b.button("Stop filtering by tags").click();
  assert.equal(b.names().length, 3);
  assert.equal(looks.getAttribute("aria-pressed"), "false");
});

test("Sync turns while files go up, is off once all are there, and is back for a file that failed or another backend", async () => {
  const at = (where, progress) => ({ connected: true, progress, files: { "m1.png": { where }, "m2.mp4": { where: "both" }, "e1.mp4": { where: "local", quiet: true } } });
  let state = at("local", { files: 1, bytes: 5, total: 10, failed: 0, name: "m1.png" });
  const b = await bin({ mediaSync: async () => state });
  const sync = [...b.host.querySelectorAll("button")].find((x) => x.title.startsWith("Sync:"));
  assert.deepEqual([sync.disabled, sync.getAttribute("aria-busy"), sync.classList.contains("cx-turning")], [true, "true", true]);
  assert.match(sync.title, /sending 1 file to/);
  state = at("both", { files: 0, bytes: 0, total: 0, failed: 0, name: "" });
  b.say("backend"); await tick();
  assert.deepEqual([sync.disabled, sync.classList.contains("cx-turning")], [true, false], "all there: nothing to press, finished work is not counted");
  assert.match(sync.title, /every file is on the backend/);
  state = at("local", { files: 0, bytes: 0, total: 0, failed: 1, name: "" });
  b.say("backend"); await tick();
  assert.deepEqual([sync.disabled, sync.classList.contains("cx-turning")], [false, false]);
  state = { connected: false, files: { "m1.png": { where: "local" } } };
  b.say("backend"); await tick();
  assert.equal(sync.disabled, true, "no backend, nowhere to send");
});

test("before the backend answered nothing is said to be missing there, and a failed look takes the line of text away", async () => {
  const line = { files: 1, bytes: 5e6, total: 10e6, failed: 0, name: "m1.png", checking: 0 };
  let answer = async () => ({ connected: true, progress: { ...line, files: 0, bytes: 0, total: 0, checking: 2 }, files: { "m1.png": { where: "local", asked: false }, "m2.mp4": { where: "both", asked: true } } });
  const b = await bin({ mediaSync: () => answer() });
  const sync = [...b.host.querySelectorAll("button")].find((x) => x.title.startsWith("Sync:"));
  const said = () => [...b.host.querySelectorAll("*")].some((n) => !n.children.length && /Sending to the backend/.test(n.textContent) && !n.closest("[hidden]"));
  assert.match(sync.title, /asking the backend/);
  assert.deepEqual([sync.classList.contains("cx-turning"), sync.disabled, said()], [true, true, false]);
  answer = async () => ({ connected: true, progress: line, files: { "m1.png": { where: "local", asked: true } } });
  b.say("backend"); await tick();
  assert.equal(said(), true);
  assert.match(b.host.textContent, /\(rooftop at dusk\.png\)/, "the file is named as the bin names it");
  answer = async () => { throw new Error("restarting"); };
  b.say("backend"); await tick();
  assert.deepEqual([said(), sync.classList.contains("cx-turning")], [false, false]);
  answer = async () => ({ connected: false, files: {} });
  b.say("backend"); await tick();                            // nothing is asked again after this
});

test("Select all picks what is shown, Deselect all nothing, and a pulled rectangle adds to what was picked", async () => {
  const b = await bin();
  const picks = () => [...b.host.querySelectorAll(".cx-cell.cx-on")].map((x) => FILES.find((f) => x.textContent.includes(f.name)).id);
  assert.ok(b.button("Select all").closest("[hidden]"), "only in Select mode");
  [...b.host.querySelectorAll("button")].find((x) => /^Select:/.test(x.title)).click();
  assert.ok(b.button("Deselect all").disabled);
  b.button("Select all").click();
  assert.deepEqual(picks().sort(), ["m1", "m2", "m3"], "finished work on the other tab is left out");
  assert.ok(b.button("Select all").disabled);
  assert.equal(b.button("Delete the picked files").textContent, "3");
  b.button("Deselect all").click();
  assert.deepEqual(picks(), []);
  // three tiles side by side, 100 wide with a gap of 10
  const wrap = b.host.querySelector(".cx-gallery-wrap"), box = (l, t, w, h) => ({ left: l, top: t, right: l + w, bottom: t + h, width: w, height: h });
  wrap.getBoundingClientRect = () => box(0, 0, 330, 100);
  const tiles = [...wrap.querySelectorAll(".cx-cell:not(.cx-cell-add)")];
  tiles.forEach((n, i) => { n.getBoundingClientRect = () => box(i * 110, 0, 100, 100); });
  const send = (to, type, x, y) => to.dispatchEvent(new window.MouseEvent(type, { bubbles: true, cancelable: true, button: 0, clientX: x, clientY: y }));
  tiles[2].click();
  send(tiles[0], "pointerdown", 50, 50);
  send(window, "pointermove", 52, 50);
  assert.equal(wrap.querySelector(".cx-sweep"), null, "a small shake is a click");
  send(window, "pointermove", 150, 60);
  assert.ok(wrap.querySelector(".cx-sweep"));
  assert.deepEqual(picks().sort(), ["m1", "m2", "m3"]);
  send(window, "pointermove", 90, 60);
  assert.equal(picks().length, 2, "a tile the rectangle left is not picked any more");
  send(window, "pointerup", 90, 60);
  send(tiles[0], "click", 90, 60);
  assert.equal(picks().length, 2, "the click that ends the pull picks nothing");
  assert.equal(wrap.querySelector(".cx-sweep"), null);
  await tick();
  tiles[0].click();
  assert.equal(picks().length, 1, "clicks work again");
  b.button("Done selecting: leave Select mode").click();
  send(tiles[0], "pointerdown", 50, 50);
  send(window, "pointermove", 150, 60);
  assert.equal(wrap.querySelector(".cx-sweep"), null, "off outside Select mode, where a tile is dragged to the timeline");
  send(window, "pointerup", 150, 60);
});

test("a tag is taken off, and files are deleted, for all the files picked together", async () => {
  const gone = [], b = await bin({ deleteMedia: async (id) => { gone.push(id); } });
  [...document.querySelectorAll("button")].find((x) => /^Select/.test(x.title)).click();
  b.button("Select all").click();
  b.menu("m2"); b.row("Tags").click();
  assert.equal(document.querySelector(".cx-menu-text").textContent, "Tags: city, night", "the tags of all of them");
  b.row("Remove tag from 3 files").click(); b.row("city").click();
  await tick();
  assert.deepEqual(b.saved, [["m2", []], ["m1", ["night"]]].sort((x, y) => b.saved.findIndex((k) => k[0] === x[0]) - b.saved.findIndex((k) => k[0] === y[0])));
  b.menu("m1"); b.row("Delete 3 files from the bin").click();
  await tick();
  [...document.querySelectorAll(".cx-modal button")].find((x) => /^Delete/.test(x.textContent)).click();
  await tick(20);
  assert.deepEqual(gone.sort(), ["m1", "m2", "m3"]);
});

test("files another window added or deleted are there when this one is looked at again", async () => {
  let list = FILES.slice(0, 2), look = null, asked = 0;
  const host = document.createElement("div");
  document.body.replaceChildren(host);
  const stop = hub.setup({ host, app: { project: { project: { scenes: [] } }, dom: { onWindow: (_t, fn) => { look = fn; return () => { look = null; }; } }, api: { media: async () => { asked += 1; return { media: structuredClone(list) }; } }, mediaPeek: {}, say() {}, on: () => () => {} } });
  await tick();
  look(); await tick();
  assert.equal(asked, 2, "nothing new: one look, nothing drawn again");
  list = [FILES[2]];
  look(); await tick();
  assert.match(host.textContent, /song\.wav/);
  assert.doesNotMatch(host.textContent, /harbour/);
  stop();
  assert.equal(look, null);
});
