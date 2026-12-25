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

/** A server that keeps one project and refuses a save made from an older copy, as core/routes.py does. */
function strict(stored) {
  const state = { stored, puts: 0 };
  globalThis.fetch = async (path, init = {}) => {
    const answer = (status, body) => ({ ok: status < 400, status, json: async () => copy(body) });
    if (path.endsWith("/projects")) return answer(200, { projects: [{ id: "a" }] });
    if (!state.stored) return answer(404, { problems: ["no such project"] });
    if (init.method !== "PUT") return answer(200, state.stored);
    const body = JSON.parse(init.body);
    state.puts += 1;
    if (body.updated_at !== state.stored.updated_at) return answer(409, { problems: ["meanwhile"], project: state.stored });
    state.stored = { ...body, scenes: body.scenes.map((s) => ({ gap: 0, ...s })), updated_at: body.updated_at + 1 };          // it fills in what a scene did not say
    return answer(200, state.stored);
  };
  return state;
}

test("a window that heard nothing of the other one joins its edit to the newer project", async () => {
  const real = globalThis.fetch;
  const server = strict({ id: "a", name: "A", scenes: [{ id: "s1", text: "" }], editor_settings: {}, updated_at: 1 });
  try {
    let joined = 0;
    const one = createProject({}), old = createProject({ onJoined: () => { joined += 1; } });
    await one.start(); await old.start();
    one.setScene("s1", "text", "a lake"); one.addScene();
    await one.flush();
    old.setPref("view", "list");
    await old.flush();
    assert.deepEqual(server.stored.scenes.map((s) => s.text), ["a lake", ""]);
    assert.equal(server.stored.editor_settings.view, "list");
    assert.deepEqual([old.scenes.length, old.unsaved, joined], [2, false, 1]);
    one.setScene("s1", "text", "a lake at night");           // and the first window finds the other's change the same way
    await one.flush();
    assert.deepEqual([server.stored.scenes[0].text, server.stored.editor_settings.view], ["a lake at night", "list"]);
    one.setScene("s1", "text", "a lake at noon"); await one.flush();
    const puts = server.puts;
    one.undo(); await one.flush();                           // a step back is saved like any edit, not taken for an older copy
    assert.deepEqual([server.puts, server.stored.scenes[0].text], [puts + 1, "a lake at night"]);
  } finally { globalThis.fetch = real; }
});

test("a scene made and removed here does not come back when the other window saved in between", async () => {
  const real = globalThis.fetch;
  const server = strict({ id: "a", name: "A", scenes: [{ id: "s1", text: "", gap: 0 }], negative: "", updated_at: 1 });
  try {
    const one = createProject({}), two = createProject({});
    await one.start();
    const made = one.addScene();
    await one.flush();
    assert.equal(one.scenes[1].gap, 0);
    await two.start();
    two.setNegative("blur"); await two.flush();
    one.removeScene(made.id); await one.flush();
    assert.deepEqual([server.stored.scenes.map((s) => s.id), server.stored.negative], [["s1"], "blur"]);
  } finally { globalThis.fetch = real; }
});

test("a project deleted in another window is said once and lets go of this one", async () => {
  const real = globalThis.fetch;
  const server = strict({ id: "a", name: "A", scenes: [{ id: "s1", text: "" }], updated_at: 1 });
  try {
    const said = [];
    const p = createProject({ onError: (err) => said.push(err.status) });
    await p.start();
    server.stored = null;
    p.setScene("s1", "text", "one"); await p.flush();
    p.setScene("s1", "text", "two"); await p.flush();
    assert.deepEqual([said, p.gone, p.unsaved], [[404], true, false]);
    server.stored = { id: "b", name: "B", scenes: [], updated_at: 5 };
    await p.open("b");
    assert.deepEqual([p.project.id, p.gone], ["b", false]);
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

test("a project deleted in the other window is known at the next look, not after the next edit", async () => {
  const real = globalThis.fetch;
  const server = strict({ id: "a", name: "A", scenes: [{ id: "s1", text: "" }], editor_settings: {}, updated_at: 1 });
  try {
    const said = [], p = createProject({ onError: (err) => said.push(err.status) });
    await p.start();
    server.stored = null;
    assert.equal(await p.catchUp("a"), false);
    assert.equal(p.gone, true);
    await p.catchUp("a");
    assert.deepEqual(said, [404], "said once");
  } finally { globalThis.fetch = real; }
});

test("closing the page asks when the last save did not arrive, and an unanswered save says so in words", async () => {
  const real = globalThis.fetch;
  strict({ id: "a", name: "A", scenes: [{ id: "s1", text: "" }], editor_settings: {}, updated_at: 1 });
  try {
    const said = [], p = createProject({ onError: (err, first) => said.push([err.message, err.away, first]) });
    await p.start();
    p.setScene("s1", "text", "typed");
    assert.equal(p.atRisk, false, "a small project is written while the page closes");
    const server = globalThis.fetch;
    globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
    await p.flush();
    assert.equal(p.atRisk, true);
    assert.deepEqual(said, [["FunUI does not answer. It may be closed or starting again.", true, true]]);
    globalThis.fetch = server;
    await p.flush();
    assert.deepEqual([p.atRisk, p.unsaved], [false, false]);
  } finally { globalThis.fetch = real; }
});
