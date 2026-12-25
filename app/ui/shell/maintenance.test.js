import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../composer/tests/_dom.js";

test.before(() => setupDom());
const tick = (ms = 30) => new Promise((r) => setTimeout(r, ms));

test("Restart backend says it is restarting once, not twice", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  // The server answers that it is restarting, then stays down.
  const api = { git: async () => ({ ok: true, restarting: true }), health: async () => { throw new Error("down"); } };
  const m = createMaintenance({ api, flush: async () => {} });
  m.restart();
  await tick();
  [...document.querySelectorAll("button")].find((b) => /Restart and keep/.test(b.textContent)).click();
  await tick(100);
  const said = (document.body.textContent.match(/Restarting the backend…/g) || []).length;
  assert.equal(said, 1, "the working card repeats the restarting line");
});
test("Restart backend offers keep, clean and cancel, and sends the one picked", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const sent = [];
  const api = { git: async (action, body) => { sent.push([action, body]); return { ok: true, restarting: true }; }, health: async () => { throw new Error("down"); } };
  createMaintenance({ api, flush: async () => {} }).restart();
  await tick();
  const labels = [...document.querySelectorAll("button")].map((b) => b.textContent);
  assert.ok(["Restart and keep", "Restart and clean", "Cancel"].every((l) => labels.some((x) => x.includes(l))), labels.join("|"));
  [...document.querySelectorAll("button")].find((b) => /Restart and clean/.test(b.textContent)).click();
  await tick(100);
  assert.deepEqual(sent[0], ["restart", { mode: "clean" }]);
});
test("Restart backend cannot open while an add-on is installing", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const api = { health: async () => ({ maintenance: { phase: "installing" } }) };
  await createMaintenance({ api, flush: async () => {} }).restart();
  assert.equal([...document.querySelectorAll("button")].some((b) => /Restart and keep|Restart and clean/.test(b.textContent)), false);
  assert.match(document.body.textContent, /Wait for the add-on install to finish/);
});
test("Restart backend says which modules it will install on the way up", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const api = { addons: async () => [{ title: "Sharp Hands", state: "pending" }, { title: "Other", state: "installed" }], git: async () => ({ ok: true, restarting: true }), health: async () => { throw new Error("down"); } };
  createMaintenance({ api, flush: async () => {} }).restart();
  await tick(100);
  const text = document.body.textContent;
  [...document.querySelectorAll("button")].find((b) => /Restart and keep/.test(b.textContent))?.click();
  assert.match(text, /download and install: Sharp Hands/);
  assert.doesNotMatch(text, /Other/);
});
// The restart card polls the stopped server forever by design, so the process is ended when the test is done.
test.after(() => { teardownDom(); setTimeout(() => process.exit(0), 10); });

test("the page reloads itself once when the app or the backend comes back as a new run", async () => {
  const { watchRestarts } = await import("./maintenance.js");
  let h = { ok: true, boot: "a", backend: "x" }, reloads = 0, saved = 0;
  const w = watchRestarts({ api: { health: async () => { if (!h) throw new Error("down"); return h; } }, flush: async () => { saved += 1; }, reload: () => { reloads += 1; }, timers: { set: () => 0 } });
  await tick(); await w.look();
  assert.equal(reloads, 0, "same run: nothing");
  h = { ok: true, boot: "a", backend: "" }; await w.look();
  assert.equal(reloads, 0, "the backend is down for a moment: nothing");
  h = null; await w.look();
  assert.equal(reloads, 0, "everything down: nothing");
  h = { ok: true, boot: "a", backend: "y" }; await w.look(); await w.look();
  assert.equal(reloads, 1, "the backend came back as a new run: one reload, edits saved first");
  assert.equal(saved, 1);
});
test("a backend connected for the first time, or another one, leaves the page as it is", async () => {
  const { watchRestarts } = await import("./maintenance.js");
  let h = { ok: true, boot: "a", backend: "", where: "" }, reloads = 0;
  const w = watchRestarts({ api: { health: async () => h }, flush: async () => {}, reload: () => { reloads += 1; }, timers: { set: () => 0 } });
  await tick();
  for (const [backend, where] of [["x", "http://127.0.0.1:1"], ["", ""], ["x", "http://127.0.0.1:1"], ["y", "http://127.0.0.1:2"]]) { h = { ...h, backend, where }; await w.look(); }
  assert.equal(reloads, 0);
  h = { ...h, backend: "z" }; await w.look();
  assert.equal(reloads, 1, "the same backend started again");
});
test("a new run of the app itself reloads the page, and a failed save does not", async () => {
  const { watchRestarts } = await import("./maintenance.js");
  let h = { ok: true, boot: "a", backend: "" }, reloads = 0, ok = false;
  const w = watchRestarts({ api: { health: async () => h }, flush: async () => { if (!ok) throw new Error("no"); }, reload: () => { reloads += 1; }, timers: { set: () => 0 } });
  await tick();
  h = { ok: true, boot: "b", backend: "" }; await w.look();
  assert.equal(reloads, 0, "edits could not be saved: stay");
  ok = true; await w.look();
  assert.equal(reloads, 1);
});

test("the hard reload fetches the page's files past the cache before it reloads", async () => {
  const { hardReload } = await import("./maintenance.js");
  const asked = [], order = []; let dropped = 0;
  const win = { location: { href: "http://h/fun/", origin: "http://h", reload: () => order.push("reload") },
    performance: { getEntriesByType: () => [{ name: "http://h/fun/a.js" }, { name: "http://other/x.js" }] },
    fetch: async (u, o) => { asked.push([u, o.cache]); order.push("fetch"); return { arrayBuffer: async () => new ArrayBuffer(1) }; },
    caches: { keys: async () => ["k"], delete: async () => { dropped += 1; } } };
  await hardReload({ win });
  assert.deepEqual(asked, [["http://h/fun/", "reload"], ["http://h/fun/a.js", "reload"]]);
  assert.equal(dropped, 1);
  assert.equal(order.at(-1), "reload");
});

test("an install holds Generate with the reason, keeps holding while the backend restarts, and a failure lets go with its reason", async () => {
  const { watchRestarts } = await import("./maintenance.js");
  let h = { ok: true, boot: "a", backend: "x", addon_restart: false, maintenance: { phase: "installing", message: "Installing Fake. FunUI will ask before restarting.", detail: "Collecting thing" } };
  let t = 0; const held = [], failed = [], restart = [];
  const w = watchRestarts({ api: { health: async () => h }, flush: async () => {}, reload: () => {}, now: () => t, giveUp: 1000, onBlock: (s) => held.push(s), onFailed: (e) => failed.push(e), onState: (_m, needed) => restart.push(needed) });
  await tick(); await w.look();
  assert.match(held[held.length - 1].text, /Installing Fake.*Collecting thing/);
  h = { ok: true, boot: "a", backend: "", maintenance: null }; t = 500; await w.look();
  assert.match(held[held.length - 1].text, /restarting/, "down while it restarts: still held");
  t = 5000; await w.look();
  assert.equal(held[held.length - 1].lost, true, "no answer for too long: a way out is named");
  h = { ok: true, boot: "a", backend: "x", addon_restart: true, maintenance: { phase: "failed", error: "Fake could not be installed: no match" } }; await w.look();
  assert.equal(held[held.length - 1], null, "failed: released");
  assert.deepEqual(failed, ["Fake could not be installed: no match"]);
  assert.equal(restart.at(-1), true, "a successful sibling can leave a restart needed after a failure");
  w.stop();
});

test("Update says an update is available when only the backend runs older code", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const gs = { ok: true, branch: "milestone", behind: 0, dirty: false };
  const m = createMaintenance({ api: { health: async () => ({ backend: "" }), gitFull: async () => gs, gitBackend: async () => ({ behind: true, say: "The backend runs older code than this app." }) }, flush: async () => {} });
  const h = await m.hints();
  assert.match(h.update, /^Update available for the backend: The backend runs older code/);
  assert.equal(h.backendBehind, true);
  assert.equal(h.noBackend, true);
  assert.equal(h.updateAvailable, true);
  const same = createMaintenance({ api: { health: async () => ({ backend: "" }), gitFull: async () => gs, gitBackend: async () => ({ behind: false, say: "" }) }, flush: async () => {} });
  assert.equal((await same.hints()).update, "origin/milestone up to date");
  assert.equal((await same.hints()).updateAvailable, false);
  const both = createMaintenance({ api: { health: async () => ({ backend: "" }), gitFull: async () => ({ ...gs, behind: 2 }), gitBackend: async () => ({ behind: true, say: "x." }) }, flush: async () => {} });
  assert.match((await both.hints()).update, /^2 commit\(s\) behind origin\/milestone · Update available for the backend: x\.$/);
  assert.equal((await both.hints()).updateAvailable, true);
  const nowhere = (branch) => createMaintenance({ api: { health: async () => ({ backend: "" }), gitFull: async () => ({ ...gs, branch, on_origin: false }) }, flush: async () => {} }).hints();
  assert.match((await nowhere("old")).update, /^origin has no old branch, so there is nothing to update to/);
  assert.match((await nowhere("HEAD")).update, /^On a single commit, not on a branch/);
  const back = (rollback_target) => createMaintenance({ api: { health: async () => ({ backend: "" }), gitFull: async () => ({ ...gs, rollback_target }) }, flush: async () => {} }).hints();
  assert.equal((await back({ commit: "1a2b3c4d5e6f", branch: "stable", version: "6.0.0" })).rollback, "Undo the last update: back to v6.0.0 on stable, commit 1a2b3c4d");
  assert.equal((await back({ commit: "1a2b3c4d5e6f", version: "" })).rollback, "Undo the last update: back to commit 1a2b3c4d");
});
test("Switch branch lists the branches and sends the one picked", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const sent = [];
  const api = { gitFull: async () => ({ ok: true, branch: "stable", branches: ["stable", "milestone"] }), git: async (a, b) => { sent.push([a, b]); return { ok: true, restarting: true, updated: false }; }, health: async () => { throw new Error("down"); } };
  createMaintenance({ api, flush: async () => {} }).switchBranch();
  await tick(100);
  [...document.querySelectorAll("button")].find((b) => /milestone/.test(b.textContent)).click();
  await tick(100);
  [...document.querySelectorAll("button")].find((b) => /Go ahead/.test(b.textContent)).click();
  await tick(100);
  assert.deepEqual(sent[0], ["checkout", { branch: "milestone" }]);
});

test("Update names a package that is installed but older than FunUI needs, instead of saying all is present", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const api = { gitFull: async () => ({ ok: true, branch: "stable", branches: ["stable"] }), git: async () => ({ ok: true, restarting: false, updated: false }),
    requirements: async () => ({ ran: false, ok: true, older: [["comfy-kitchen", "0.2.20", ">=0.2.32"]] }), health: async () => ({}) };
  createMaintenance({ api, flush: async () => {} }).update();
  await tick(100);
  [...document.querySelectorAll("button")].filter((b) => /Update and keep/.test(b.textContent)).pop().click();
  await tick(100);
  assert.match(document.body.textContent, /Older than FunUI needs: comfy-kitchen 0\.2\.20 \(needs >=0\.2\.32\)/);
  assert.doesNotMatch(document.body.textContent, /all present/);
});

test("Update tells what became of the requirements of the new code, not of the old one", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  const api = { gitFull: async () => ({ ok: true, branch: "stable", branches: ["stable"] }), health: async () => ({}),
    git: async () => ({ ok: true, restarting: false, updated: true, before: "aaaa", after: "bbbb", requirements: { ran: true, ok: false, detail: "Could not install: newpkg>=2" } }),
    requirements: async () => ({ ran: false, ok: true, older: [] }) };
  createMaintenance({ api, flush: async () => {} }).update();
  await tick(100);
  [...document.querySelectorAll("button")].filter((b) => /Update and keep/.test(b.textContent)).pop().click();
  await tick(100);
  assert.match(document.body.textContent, /Could not install: newpkg>=2/);
});
test("a failed dependency install is a notice: one button, and the command stands on a line of its own", async () => {
  document.body.replaceChildren();
  const { createMaintenance } = await import("./maintenance.js");
  const api = { gitFull: async () => ({ ok: true, branch: "x", behind: 1 }), requirements: async () => ({ ran: true, ok: false, detail: "pip said no\npip install y" }), git: async () => ({ updated: true, before: "a", after: "b" }), health: async () => { throw new Error("down"); } };
  createMaintenance({ api, flush: async () => {} }).update();
  await tick();
  [...document.querySelectorAll("button")].findLast((b) => /Update and keep/.test(b.textContent)).click();
  await tick(60);
  const card = [...document.querySelectorAll(".cx-modal")].find((m) => /Dependencies failed/.test(m.textContent));
  assert.deepEqual([...card.querySelectorAll(".cx-btn")].map((b) => b.textContent), ["OK"]);
  assert.ok(card.querySelector(".cx-t-lines").textContent.includes("pip install y\n\nFunUI was updated"));
});

test("Update offers keep, clean and cancel and sends the one picked; with no backend it only asks whether to go ahead", async () => {
  const { createMaintenance } = await import("./maintenance.js");
  for (const [backend, button, mode] of [["b1", /Update and clean/, "clean"], ["b1", /Update and keep/, "keep"], ["b1", /^Cancel$/, null], ["", /Go ahead/, "keep"]]) {
    document.body.replaceChildren();
    const sent = [];
    const api = { gitFull: async () => ({ ok: true, branch: "stable" }), health: async () => ({ ok: true, backend }), requirements: async () => ({ ran: false, ok: true }),
      git: async (action, body) => { sent.push([action, body]); return { restarting: false }; } };
    createMaintenance({ api, flush: async () => {} }).update();
    await tick(100);
    assert.equal(/Update and clean/.test(document.body.textContent), backend !== "");
    [...document.querySelectorAll("button")].findLast((b) => button.test(b.textContent)).click();
    await tick(100);
    assert.deepEqual(sent, mode ? [["update", { branch: "stable", mode }]] : []);
  }
});
