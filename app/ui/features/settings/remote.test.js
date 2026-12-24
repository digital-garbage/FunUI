import test from "node:test";
import assert from "node:assert/strict";
import { createDom } from "../../shell/dom.js";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { forgetSystem, machine } from "./about.js";

let remote;
test.before(async () => { setupDom(); ({ remote } = await import("./remote.js")); });
test.after(() => teardownDom());

const later = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const mount = (api) => { const page = remote({ dom: createDom(), api })(); document.body.append(page.node); return page; };
const buttons = (page) => [...page.node.querySelectorAll("button")];
const click = (page, text) => buttons(page).find((b) => b.textContent.includes(text)).click();
const type = (page, label, value) => {
  const input = [...page.node.querySelectorAll("input")].find((i) => (i.getAttribute("aria-label") || i.placeholder || "").length
    && (i.closest("[data-label]") || i).outerHTML && page.node.textContent.includes(label) && i.placeholder.startsWith(
    label === "SSH address" ? "root@" : label === "Or a link" ? "https" : "~"));
  input.value = value;
};

test("a backend found on this computer is named, with what was tried", async () => {
  const page = mount({ backend: async () => ({ phase: "connected", how: "running", where: "http://127.0.0.1:8190", tried: ["Found a backend running on this computer (port 8190)."] }) });
  await later();
  assert.ok(page.node.textContent.includes("already running on this computer"));
  assert.ok(page.node.textContent.includes("port 8190"));
  assert.ok(buttons(page).some((b) => b.textContent.includes("Disconnect")));
});

test("no backend says so, and that everything else still works", async () => {
  const page = mount({ backend: async () => ({ phase: "none", tried: ["No backend is running on this computer."] }) });
  await later();
  assert.ok(page.node.textContent.includes("No backend is connected"));
  assert.ok(!buttons(page).some((b) => b.textContent.includes("Disconnect")));
});

test("an SSH address is sent as typed, including a custom port", async () => {
  const sent = [];
  const page = mount({
    backend: async () => ({ phase: "none" }),
    backendConnect: async (t) => { sent.push(t); return { phase: "connected", how: "remote", where: "http://127.0.0.1:5555" }; },
  });
  await later();
  type(page, "SSH address", "ssh -p 39317 root@ssh1.example.net");
  click(page, "Connect");
  await later();
  assert.deepEqual(sent[0], { kind: "ssh", host: "root@ssh1.example.net", port: 39317 });
  assert.ok(page.node.textContent.includes("a remote backend"));
});

test("a new SSH host shows its fingerprints and connects only when they are accepted", async () => {
  const sent = [];
  const page = mount({
    backend: async () => ({ phase: "none" }),
    backendConnect: async (t) => {
      sent.push(t);
      if (!t.trust) throw Object.assign(new Error("FunUI has not connected to box before."), { status: 409, body: { fingerprints: [{ kind: "ED25519", fingerprint: "SHA256:abc" }] } });
      return { phase: "connected", how: "remote", where: "x" };
    },
  });
  await later();
  type(page, "SSH address", "root@box");
  click(page, "Connect");
  await later();
  assert.ok(page.node.textContent.includes("SHA256:abc"));
  click(page, "They match");
  await later();
  assert.deepEqual(sent[1].trust, ["SHA256:abc"]);
});

test("a link is used when one is pasted", async () => {
  const sent = [];
  const page = mount({ backend: async () => ({ phase: "none" }), backendConnect: async (t) => { sent.push(t); return { phase: "connected", how: "remote" }; } });
  await later();
  type(page, "Or a link", "https://backend.example.com/fun/?key=k");
  click(page, "Connect");
  await later();
  assert.deepEqual(sent[0], { kind: "url", address: "https://backend.example.com/fun/?key=k" });
});

test("connecting refreshes the machine details shown by About", async () => {
  forgetSystem();
  let systems = 0;
  const api = {
    system: async () => ({ host: ++systems === 1 ? "old backend" : "new backend" }),
    backend: async () => ({ phase: "none" }),
    backendConnect: async () => ({ phase: "connected", how: "remote" }),
  };
  const page = mount(api);
  await later();
  assert.equal((await machine(api)).host, "old backend");
  type(page, "SSH address", "root@new-box");
  click(page, "Connect");
  await later();
  assert.equal((await machine(api)).host, "new backend");
  assert.equal(systems, 2);
  forgetSystem();
});

test("reconnecting refreshes the machine details shown by About", async () => {
  forgetSystem();
  let systems = 0;
  const api = {
    system: async () => ({ host: ++systems === 1 ? "old backend" : "new backend" }),
    backend: async () => ({ phase: "none", last: "root@new-box" }),
    backendReconnect: async () => ({ phase: "connected", how: "remote" }),
  };
  const page = mount(api);
  await later();
  assert.equal((await machine(api)).host, "old backend");
  click(page, "Reconnect to");
  await later();
  assert.equal((await machine(api)).host, "new backend");
  assert.equal(systems, 2);
  forgetSystem();
});

test("disconnecting clears the machine details shown by About", async () => {
  forgetSystem();
  let systems = 0;
  const api = {
    system: async () => {
      if (++systems === 1) return { host: "old backend" };
      throw new Error("no backend connected");
    },
    backend: async () => ({ phase: "connected", how: "remote" }),
    backendDisconnect: async () => ({ phase: "none" }),
  };
  const page = mount(api);
  await later();
  assert.equal((await machine(api)).host, "old backend");
  click(page, "Disconnect");
  await later();
  assert.equal(await machine(api), null);
  assert.equal(systems, 2);
  forgetSystem();
});

test("a connected backend hides the address, key and link rows and the Connect buttons, leaving only Disconnect", async () => {
  const page = mount({ backend: async () => ({ phase: "connected", how: "remote", where: "http://127.0.0.1:5555", tried: [] }) });
  await later();
  assert.ok(page.node.textContent.includes("Connected to a remote backend"));
  assert.equal(page.node.querySelectorAll("input").length, 0);
  assert.deepEqual(buttons(page).filter((b) => !b.closest("[hidden]")).map((b) => b.textContent.trim()), ["Disconnect"]);
});

test("after Disconnect the form is back with what was typed before", async () => {
  let phase = "none";
  const page = mount({
    backend: async () => ({ phase }),
    backendConnect: async () => { phase = "connected"; return { phase, how: "remote", where: "x" }; },
    backendDisconnect: async () => { phase = "none"; return { phase }; },
  });
  await later();
  type(page, "SSH address", "root@box");
  click(page, "Connect");
  await later();
  assert.equal(page.node.querySelectorAll("input").length, 0);
  click(page, "Disconnect");
  await later();
  assert.ok(page.node.querySelectorAll("input").length >= 3);
  assert.ok([...page.node.querySelectorAll("input")].some((i) => i.value === "root@box"));
});

test("a remembered remote can be forgotten, so nothing keeps calling a dead server", async () => {
  let remembered = "root@box over SSH";
  const page = mount({
    backend: async () => ({ phase: "none", remembered }),
    backendForget: async () => { remembered = ""; return { phase: "none", remembered }; },
  });
  await later();
  assert.ok(page.node.textContent.includes("root@box over SSH"));
  click(page, "Forget the last connection");
  await later();
  assert.ok(!buttons(page).some((b) => b.textContent.includes("Forget")));
  assert.ok(page.node.textContent.includes("Forgotten"));
});

test("the backend's files show their size, and Clean empties them once confirmed", async () => {
  let cleaned = 0;
  const page = mount({ backend: async () => ({ phase: "connected", how: "remote" }), backendStorage: async () => ({ files: 3, bytes: 5 * 2 ** 30 }),
    cleanBackendStorage: async () => { cleaned += 1; return { removed: 3, freed: 5 * 2 ** 30, files: 0, bytes: 0 }; } });
  await later();
  assert.match(page.node.textContent, /5\.0 GB/);
  click(page, "Clean");
  await later();
  assert.equal(cleaned, 0, "asked first");
  [...document.querySelectorAll(".cx-modal button")].find((b) => b.textContent.trim() === "Clean").click();
  await later();
  assert.equal(cleaned, 1);
  assert.match(page.node.textContent, /Empty/);
  assert.equal(buttons(page).find((b) => b.textContent.trim() === "Clean").disabled, true);
});

test("a backend that cannot say how much it keeps shows no such row", async () => {
  const page = mount({ backend: async () => ({ phase: "connected", how: "remote" }), backendStorage: async () => { throw new Error("Not Found"); } });
  await later();
  const clean = buttons(page).find((b) => b.textContent.trim() === "Clean");
  assert.ok(clean.closest("[hidden]"));
});

test("while a lost backend is looked for, the page follows how it ends, also when it was cancelled elsewhere", async () => {
  let state = { phase: "reconnecting", tried: ["http://x stopped answering."] };
  const page = mount({ backend: async () => state });
  await later();
  assert.match(page.node.textContent, /Reconnecting to the last backend/);
  state = { phase: "none", tried: ["Reconnecting was cancelled."] };
  await later(1700);
  assert.doesNotMatch(page.node.textContent, /Reconnecting to the last/);
  assert.match(page.node.textContent, /No backend is connected/);
  page.node.remove();
});
