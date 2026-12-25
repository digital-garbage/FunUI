import test from "node:test";
import assert from "node:assert/strict";

test("marking stays independent of playback even at the bottom edge", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { mark } = await import("./mark.js");
    const target = {};
    await mark({ render: { media: { filename: "forest.mp4" } } }, target, "extra");
    const video = document.querySelector("video");
    assert.equal(video.controls, false);
    const rect = () => ({ left: 10, top: 10, width: 200, height: 200 });
    video.getBoundingClientRect = rect;
    const viewer = video.closest(".cx-viewer");
    viewer.getBoundingClientRect = rect;
    const surface = viewer.lastElementChild;
    Object.defineProperties(video, { videoWidth: { value: 200 }, videoHeight: { value: 100 },
      duration: { value: 3 }, readyState: { value: 1 } });
    let pauses = 0;
    video.pause = () => { pauses++; };
    video.play = async () => video.dispatchEvent(new window.Event("play"));
    video.load = () => {};
    video.dispatchEvent(new window.Event("loadedmetadata"));
    assert.equal(surface.style.top, "50px");
    const button = (name) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name);
    button("Play").click();
    assert.ok(button("Pause"));
    const seek = document.querySelector('input[aria-label="Seek video"]');
    assert.equal(viewer.contains(seek), false);
    seek.value = "1.5";
    seek.dispatchEvent(new window.Event("input"));
    assert.equal(video.currentTime, 1.5);
    assert.equal(surface.firstElementChild.style.display, "none");
    for (const x of [11, 209]) {
      surface.dispatchEvent(new window.MouseEvent("click", { clientX: x, clientY: 159 }));
      assert.equal(surface.firstElementChild.style.left, x === 11 ? "0%" : "75%");
      assert.equal(surface.firstElementChild.style.top, "75%");
    }
    assert.equal(pauses, 3);
    button("Use marks").click();
    assert.equal(target.cell, 15);

    const missing = {};
    await mark({ render: { expandedText: "Blue kite, red kite" } }, missing, "missing");
    const field = document.querySelector("textarea");
    field.setSelectionRange(15, 19);
    [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Use marks").click();
    assert.deepEqual(missing, { words: "kite", positions: { kite: [1, 2] } });

    const pick = async (from, to) => {
      const out = {};
      await mark({ render: { expandedText: "Blue kite, red kite" } }, out, "missing");
      const fields = document.querySelectorAll("textarea");
      fields[fields.length - 1].setSelectionRange(from, to);
      [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Use marks").pop().click();
      return out;
    };
    assert.deepEqual(await pick(0, 19), { words: "Blue kite red kite", positions: { kite: [[0, 1], 2] } }, "both copies stay marked");
    assert.deepEqual(await pick(1, 3), { words: "Blue" }, "a part of a word marks the word");
    assert.deepEqual(await pick(9, 11), {}, "no letters, no mark");

    const dropped = {};
    await mark({ render: { expandedText: "Blue kite, red kite" } }, dropped, "missing");
    const box = [...document.querySelectorAll("textarea")].pop();
    const said = () => [...document.querySelectorAll(".cx-hint")].map((n) => n.textContent).filter((t) => /^(Marked|Nothing)/.test(t)).pop();
    box.setSelectionRange(0, 4);
    box.dispatchEvent(new window.Event("select"));
    assert.equal(said(), "Marked: Blue");
    box.setSelectionRange(7, 7);
    box.dispatchEvent(new window.Event("blur"));
    assert.equal(said(), "Nothing is marked yet.");
    [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Use marks").pop().click();
    assert.deepEqual(dropped, {}, "a highlight that was clicked away marks nothing");

    const many = {}, words = [..."abcdefghijklmnopqr"].map((x) => x.repeat(3)).join(" ");
    await mark({ render: { expandedText: words } }, many, "missing");
    [...document.querySelectorAll("textarea")].pop().setSelectionRange(0, words.length);
    [...document.querySelectorAll("textarea")].pop().dispatchEvent(new window.Event("select"));
    assert.match(said(), /only the first 16 words count/);
    [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Use marks").pop().click();
    assert.equal(many.words.split(" ").length, 16);
  } finally { teardownDom(); }
});
