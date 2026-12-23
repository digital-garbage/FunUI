import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";

const dom = new JSDOM("<!doctype html><body></body>", { pretendToBeVisual: true, url: "http://localhost/" });
Object.assign(globalThis, { window: dom.window, document: dom.window.document, HTMLElement: dom.window.HTMLElement, Node: dom.window.Node, localStorage: dom.window.localStorage, requestAnimationFrame: (f) => setTimeout(f, 0) });

const { pick } = await import("./mediapick.js");
const api = { media: async () => ({ media: [{ id: "a1", name: "fox.png", kind: "image" }, { id: "v1", name: "clip.mp4", kind: "video" }, { id: "s1", name: "song.wav", kind: "audio" }] }) };

test("the picker shows previews of the media of the asked kinds and a click picks one", async () => {
  const got = pick(api, { title: "First frame", kinds: ["image", "video"], multiple: false });
  await new Promise((r) => setTimeout(r, 20));
  const imgs = [...document.querySelectorAll(".cx-cell-img")].map((i) => i.getAttribute("src"));
  assert.deepEqual(imgs, ["/fun/api/media/a1/thumb", "/fun/api/media/v1/thumb"]);        // no audio here, and a real thumbnail for each
  document.querySelectorAll(".cx-cell")[1].click();
  assert.deepEqual(await got, ["v1"]);
});

test("the picker finds files by name, format and tag, and keeps what was picked before the search", async () => {
  const tagged = { media: async () => ({ media: [{ id: "a1", name: "fox.png", kind: "image", tags: ["forest"] }, { id: "a2", name: "cat.jpg", kind: "image" }] }) };
  const got = pick(tagged, { title: "References", kinds: ["image"], multiple: true });
  await new Promise((r) => setTimeout(r, 20));
  document.querySelectorAll(".cx-cell")[1].click();
  const search = document.querySelector('.cx-modal input[type="search"]');
  search.value = "forest"; search.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(document.querySelectorAll(".cx-cell").length, 1);
  document.querySelector(".cx-cell").click();
  document.querySelector(".cx-modal button.cx-btn-primary, .cx-modal [class*=primary]").click();
  assert.deepEqual(await got, ["a2", "a1"]);
});

test("several: clicks toggle in the order picked, Done confirms, and a sound gets no thumbnail request", async () => {
  const got = pick(api, { title: "References", kinds: ["image", "video", "audio"], multiple: true });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(document.querySelectorAll(".cx-cell-img").length, 2);            // the audio tile is a glyph, not an image
  const cells = () => document.querySelectorAll(".cx-cell");
  cells()[2].click(); cells()[0].click();
  document.querySelector(".cx-modal button.cx-btn-primary, .cx-modal [class*=primary]")?.click();
  assert.deepEqual(await got, ["s1", "a1"]);
});
