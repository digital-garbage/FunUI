import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { steady } from "../steady.js";

const later = () => new Promise((r) => setTimeout(r, 5));
const mouse = (type, node) => node.dispatchEvent(new window.MouseEvent(type, { bubbles: true, cancelable: true, button: 0 }));

// A panel that is drawn again whenever its field is left, the way a saved setting draws its page again.
function panel(clicks) {
  const root = document.createElement("div");
  const draw = () => {
    root.innerHTML = '<input aria-label="FPS"><input aria-label="Width"><button>Add</button><button>Add</button><button disabled>Off</button>';
    root.querySelector("input").addEventListener("blur", draw);
    root.querySelectorAll("button").forEach((b, i) => b.addEventListener("click", () => clicks.push(i)));
  };
  draw();
  document.body.replaceChildren(root);
  return (sel, i = 0) => root.querySelectorAll(sel)[i];
}

test("the next field gets the cursor and the next button its click, although the panel was drawn again in between", async () => {
  setupDom();
  const stop = steady();
  try {
    const clicks = [], at = panel(clicks);
    at("input").focus();
    mouse("mousedown", at("input", 1));
    at("input").blur();                                          // what the browser does next
    await later();
    mouse("mouseup", at("input", 1));
    assert.equal(document.activeElement, at("input", 1));

    for (const [i, own] of [[1, false], [0, true]]) {            // `own`: this browser still sends the click itself
      at("input").focus();
      mouse("mousedown", at("button", i));
      at("input").blur();
      mouse("mouseup", at("button", i));
      if (own) mouse("click", at("button", i));
      await later();
    }
    assert.deepEqual(clicks, [1, 0], "each once, and the right one of two that read the same");

    at("input").focus();
    mouse("mousedown", at("button", 0));
    at("input").blur();
    mouse("mouseup", at("button", 1));                           // let go of somewhere else: no click
    mouse("mousedown", at("button", 1)); mouse("mouseup", at("button", 1));       // nothing was being left: the browser's own click is enough
    await later();
    assert.deepEqual(clicks, [1, 0]);
  } finally { stop(); teardownDom(); }
});
