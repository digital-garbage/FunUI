import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "./_dom.js";
import { baseOf } from "../internals/zlayer.js";

let c, notes;
test.before(async () => { setupDom(); ({ composer: c } = await import("../composer.js")); notes = await import("../elements/notice.js"); });
test.after(() => { notes._resetNotices(); teardownDom(); });

test("a short note given while a window is open is seen above it, and the card goes back under a window when it is gone", () => {
  const z = () => Number(document.querySelector(".cx-notices").style.zIndex);
  const lasting = c.notice.post({ title: "Backend setup", text: "Going on" });
  const win = c.modal.generic({ title: "Settings", body: c.hint.default({ text: "x" }) });
  assert.ok(z() < baseOf("modal"), "a lasting note never covers a window's buttons");
  const said = c.toast.warn({ text: "The address is empty." });
  assert.ok(z() > Number(win.node.closest(".cx-modal-layer").style.zIndex) && z() > baseOf("popover"));
  said.destroy();
  lasting.setText("Still going on");
  c.toast.info({ text: "a" }).destroy();
  assert.ok(z() < baseOf("modal"));
  win.close();
  c.toast.info({ text: "b" });
  assert.ok(z() < baseOf("modal"), "with no window open the card stays where it is");
});
