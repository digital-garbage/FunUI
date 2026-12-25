import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let system;
test.before(async () => { setupDom(); ({ system } = await import("./system.js")); });
test.after(() => teardownDom());
test.afterEach(() => document.body.replaceChildren());

test("Update turns green only when an update is available", async () => {
  for (const updateAvailable of [true, false]) {
    const app = { maintenance: { hints: async () => ({ ok: true, updateAvailable, update: "status", branch: "branch", rollback: "rollback" }) } };
    const page = system(app)();
    document.body.append(page.node);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const button = [...page.node.querySelectorAll("button")].find((b) => b.textContent.trim() === "Update");
    assert.equal(button.classList.contains("cx-btn-good"), updateAvailable);
    assert.deepEqual([...page.node.querySelectorAll(".cx-note")].map((n) => [n.textContent, n.hidden]), [["status", false], ["branch", false], ["rollback", false]], "said openly, not behind a ?");
    page.node.remove();
  }
});

test("Restart backend is greyed, with the reason, while no backend is connected", async () => {
  for (const noBackend of [true, false]) {
    const page = system({ maintenance: { hints: async () => ({ ok: true, noBackend, update: "", branch: "", rollback: "" }) } })();
    document.body.append(page.node);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const button = [...page.node.querySelectorAll("button")].find((b) => b.textContent.trim() === "Restart");
    assert.deepEqual([button.disabled, button.title], [noBackend, noBackend ? "No backend connected" : ""]);
    page.node.remove();
  }
});
