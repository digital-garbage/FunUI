import test from "node:test";
import assert from "node:assert/strict";
import { setupDom } from "./_dom.js";

setupDom();
const { composer: c } = await import("../composer.js");

test("a click whose work fails without a word is told, on a button, an icon and in a menu", async () => {
  const quiet = console.error;
  console.error = () => {};
  try {
    const failing = (text) => async () => { throw new Error(text); };
    const button = c.button.md({ label: "Go", onClick: failing("button failed") }), icon = c.iconButton.md({ icon: "undo", label: "Back", onClick: failing("icon failed") });
    document.body.append(button.node, icon.node);
    button.node.click(); icon.node.click();
    c.menu.dropdown({ anchor: button.node, items: [{ id: "x", label: "Pick me" }], onPick: failing("menu failed") });
    [...document.querySelectorAll(".cx-menu-item")].find((n) => n.textContent.includes("Pick me")).click();
    await new Promise((r) => setTimeout(r, 5));
    for (const said of ["button failed", "icon failed", "menu failed"]) assert.ok(document.body.textContent.includes(said), said);
    const fine = c.button.md({ label: "Fine", onClick: () => "nothing to wait for" });
    fine.node.click();
  } finally { console.error = quiet; }
});
