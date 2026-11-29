import test from "node:test";
import assert from "node:assert/strict";
import { createDom } from "../../shell/dom.js";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let remote;
test.before(async () => { setupDom(); ({ remote } = await import("./remote.js")); });
test.after(() => teardownDom());

const later = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const mount = (api) => { const page = remote({ dom: createDom(), api })(); document.body.append(page.node); return page; };

test("opened while already connected, the section shows who it is connected to and a Disconnect button, and does not reload the page", async () => {
  let reloads = 0;
  Object.defineProperty(globalThis, "location", { value: { reload: () => { reloads += 1; } }, configurable: true, writable: true });
  const page = mount({ remote: async () => ({ state: "on", target: "gpu1.example.com", login: {} }), disconnectRemote: async () => {} });
  await later();
  assert.equal(reloads, 0);
  assert.ok(page.node.textContent.includes("Connected to gpu1.example.com"));
  assert.ok([...page.node.querySelectorAll("button")].some((b) => b.textContent.includes("Disconnect")));
});

test("a connection that comes up while the section is open reloads the page once", async () => {
  let reloads = 0;
  Object.defineProperty(globalThis, "location", { value: { reload: () => { reloads += 1; } }, configurable: true, writable: true });
  const states = [{ state: "working", steps: ["Connecting"], login: {} }, { state: "on", target: "gpu1", login: {} }];
  mount({ remote: async () => states.length > 1 ? states.shift() : states[0], disconnectRemote: async () => {} });
  await later(1400);
  assert.equal(reloads, 1);
});

test("after a failed connection the typed address stays, so Trust names the machine the warning named", async () => {
  const sent = [];
  Object.defineProperty(globalThis, "location", { value: { reload() {} }, configurable: true, writable: true });
  let state = { state: "off", login: { host: "x.example.com", port: 22 }, steps: [] };
  const page = mount({
    remote: async () => state,
    connectRemote: async (b) => { sent.push(b); state = { state: "failed", message: "key changed", hostkey: true, login: { host: "x.example.com", port: 22 }, steps: [] }; },
    disconnectRemote: async () => {},
  });
  await later();
  const input = page.node.querySelector("input");
  input.value = "y.example.com";
  [...page.node.querySelectorAll("button")].find((b) => b.textContent.includes("Connect")).click();
  await later(1300);
  [...page.node.querySelectorAll("button")].find((b) => b.textContent.includes("Trust")).click();
  await later();
  assert.equal(sent[1].host, "y.example.com");
  assert.equal(sent[1].trust_new, true);
});
