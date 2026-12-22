import test from "node:test";
import assert from "node:assert/strict";
import { createProject } from "./project.js";
import { variableName } from "../features/composer/storytools.js";
import { plainNumber } from "../composer/elements/slider.js";

const copy = (x) => JSON.parse(JSON.stringify(x));

test("a second window takes what the first one saved, and its own edits are not thrown away", async () => {
  const real = globalThis.fetch;
  let stored = { id: "a", name: "A", scenes: [{ id: "s1", text: "old" }, { id: "s2", text: "two" }], updated_at: 1 };
  globalThis.fetch = async (path, init = {}) => {
    const ok = (body) => ({ ok: true, status: 200, json: async () => copy(body) });
    if (init.method === "PUT") { stored = { ...JSON.parse(init.body), updated_at: stored.updated_at + 1 }; return ok(stored); }
    return path.endsWith("/projects") ? ok({ projects: [{ id: "a" }] }) : ok(stored);
  };
  try {
    const told = [];
    const one = createProject({ onSaved: (id) => told.push(id) }), two = createProject({});
    await one.start(); await two.start();
    two.select("s2");
    one.setScene("s1", "text", "typed in one");
    const writing = one.flush();
    assert.equal(one.unsaved, true);                       // still on its way: not saved yet
    await writing;
    assert.equal(one.unsaved, false);
    assert.deepEqual(told, ["a"]);
    assert.equal(await two.catchUp("a"), true);
    assert.equal(two.scenes[0].text, "typed in one");
    assert.equal(two.selectedId, "s2");
    assert.equal(two.unsaved, false);
    assert.equal(await two.catchUp("a"), false);           // nothing new
    two.setScene("s2", "text", "typed in two");
    assert.equal(await two.catchUp("a"), false);           // its own edit is on its way
    await two.flush();
    assert.deepEqual(stored.scenes.map((s) => s.text), ["typed in one", "typed in two"]);
  } finally { globalThis.fetch = real; }
});

test("a project of wide letters over the keep-alive limit asks before the page closes", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = async (path) => ({ ok: true, status: 200, json: async () => (path.endsWith("/projects") ? { projects: [{ id: "a" }] } : { id: "a", scenes: [{ id: "s", text: "" }] }) });
  try {
    const p = createProject({});
    await p.start();
    p.setScene("s", "text", "狐".repeat(25000));
    assert.equal(p.atRisk, true);
    p.dropEdits();
  } finally { globalThis.fetch = real; }
});

test("a variable gets a name a prompt can use, once", () => {
  assert.equal(variableName("$my-look"), "my_look");
  assert.equal(variableName("café"), "cafe");
  assert.equal(variableName("2nd"), "_2nd");
  assert.equal(variableName("look", ["look", "look2"]), "look3");
  assert.equal(variableName("狐"), "name");
  assert.equal(variableName(""), "");
});

test("a typed comma splits thousands only where the slider goes that high", () => {
  assert.equal(plainNumber("1,000", true), "1000");
  assert.equal(plainNumber("1,234.5", true), "1234.5");
  assert.equal(plainNumber("0,500", true), "0.500");
  assert.equal(plainNumber("1,250", false), "1.250");
});
