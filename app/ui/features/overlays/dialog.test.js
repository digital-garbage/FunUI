import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

test("a picture overlay's height follows the picture's own shape, and unlocking starts from it", async () => {
  setupDom();
  try {
    const { learn } = await import("../../shell/bin.js");
    const { openDialog } = await import("./dialog.js");
    const bin = [{ id: "wide", name: "wide.png", kind: "image", width: 1000, height: 500 }, { id: "tall", name: "tall.png", kind: "image", width: 300, height: 600 }];
    learn(bin);
    let saved = null;
    openDialog({ kind: "image", existing: { id: "o", media_ref: "wide", width_px: 400, keep_aspect: true, height_px: 90, start_sec: 0, duration_sec: 3 }, bin, projectWidth: 1000, onSave: (s) => { saved = s; } });
    const input = (name) => document.querySelector(`input[aria-label="${name}"]`), change = (node, value) => { node.value = value; node.dispatchEvent(new window.Event("change", { bubbles: true })); };
    assert.deepEqual([input("Height").value, input("Height").disabled], ["200", true]);
    change(input("Width"), "600");
    assert.equal(input("Height").value, "300");
    change(document.querySelector("select"), "tall");
    assert.equal(input("Height").value, "1200");
    [...document.querySelectorAll("input[type=checkbox]")].pop().click();
    assert.deepEqual([input("Height").value, input("Height").disabled], ["1200", false]);
    [...document.querySelectorAll("button")].find((b) => b.textContent === "Save").click();
    assert.deepEqual([saved.keep_aspect, saved.width_px, saved.height_px], [false, 600, 1200]);
  } finally { teardownDom(); }
});
