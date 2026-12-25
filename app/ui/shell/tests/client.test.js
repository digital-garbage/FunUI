// Finding this browser's runs again after a reload, from the app server's queue and run records.

import test from "node:test";
import assert from "node:assert/strict";

import { queuedFor, finishedFor, leftFor } from "../client.js";

const answering = (body, ok = true) => async () => ({
  ok, status: ok ? 200 : 500, json: async () => body,
});
const item = (id, client, extra = {}) => ({ id, client, extra, state: "running" });

test("the run this browser queued is found by its client id", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c1")], pending: [] }) });
  assert.equal(got.promptId, "p1");
  assert.equal(got.running, true);
});

test("another browser's run is not adopted", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c2")], pending: [] }) });
  assert.equal(got, null);
});

test("nothing running means nothing to reattach to", async () => {
  assert.equal(await queuedFor("c1", { fetch: answering({ running: [], pending: [] }) }), null);
});

test("a queue that cannot be reached is not an error the app has to show", async () => {
  assert.equal(await queuedFor("c1", { fetch: async () => { throw new TypeError("down"); } }), null);
  assert.equal(await queuedFor("c1", { fetch: answering({}, false) }), null);
});

test("a malformed queue entry is skipped rather than crashing the load", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [null, 7, { client: "c1" }, item("p2", "c1")] }) });
  assert.equal(got.promptId, "p2");
});

test("where a run belongs travels with it, when it said so at queue time", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c1", { funui_scene_id: "s1", funui_project_id: "pr" })] }) });
  assert.deepEqual([got.sceneId, got.projectId], ["s1", "pr"]);
});

test("a run covering more than one scene carries the whole list, not just the first", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c1", { funui_scene_id: "s1", funui_scene_ids: ["s1", "s2"] })] }) });
  assert.deepEqual(got.sceneIds, ["s1", "s2"]);
});

test("a run with nowhere it said it belongs says so with null", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c1")] }) });
  assert.deepEqual([got.sceneId, got.projectId, got.sceneIds], [null, null, []]);
});

test("a run still waiting its turn is found too", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [], pending: [item("p3", "c1")] }) });
  assert.deepEqual([got.promptId, got.running], ["p3", false]);
});

test("a run under way is preferred over one still waiting", async () => {
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c1")], pending: [item("p2", "c1")] }) });
  assert.equal(got.promptId, "p1");
});

test("somebody else's pending run is not adopted either", async () => {
  assert.equal(await queuedFor("c1", { fetch: answering({ pending: [item("p2", "c9")] }) }), null);
});

const records = (map) => async (url) => {
  const id = decodeURIComponent(url.split("/").pop());
  return map[id] ? { ok: true, status: 200, json: async () => map[id] } : { ok: false, status: 404, json: async () => ({}) };
};

test("a finished run is recognised as this browser's from its record", async () => {
  const got = await finishedFor("c1", ["p1", "p2"], { fetch: records({ p2: { id: "p2", client: "c1", extra: {} } }) });
  assert.equal(got, "p2");
});

test("onFound hands back where the run belongs, without changing what this returns", async () => {
  let found = null;
  const got = await finishedFor("c1", ["p1"], {
    fetch: records({ p1: { id: "p1", client: "c1", extra: { funui_scene_id: "s1" } } }), onFound: (x) => { found = x; } });
  assert.equal(got, "p1");
  assert.equal(found.funui_scene_id, "s1");
  assert.equal(found.client_id, "c1");
});

test("onFound is never called when nothing matches", async () => {
  let called = false;
  await finishedFor("c1", ["p1"], { fetch: records({ p1: { id: "p1", client: "c2" } }), onFound: () => { called = true; } });
  assert.equal(called, false);
});

test("a finished run belonging to someone else is not adopted", async () => {
  assert.equal(await finishedFor("c1", ["p1"], { fetch: records({ p1: { id: "p1", client: "c2" } }) }), null);
});

test("a record with nothing in it is skipped, not trusted", async () => {
  assert.equal(await finishedFor("c1", ["p1"], { fetch: records({ p1: {} }) }), null);
});

test("no server to ask is not an error", async () => {
  assert.equal(await finishedFor("c1", ["p1"], { fetch: async () => { throw new TypeError("down"); } }), null);
});

test("a queued run comes back with what it was queued as", async () => {
  const made = { frames: 97, rate: 24, text: "x" };
  const got = await queuedFor("c1", { fetch: answering({ running: [item("p1", "c1", { funui_scene_id: "s1", funui_made: made })] }) });
  assert.deepEqual(got.made, made);
});

test("a run whose page was closed is taken over with what it belongs to; no answer is no run", async () => {
  const asked = [];
  const fetch = async (path, opts) => { asked.push([path, JSON.parse(opts.body)]); return { ok: true, json: async () => ({ ...item("p9", "me", { funui_scene_id: "s", funui_project_id: "pr" }), state: "done" }) }; };
  const got = await leftFor("me", { fetch });
  assert.deepEqual([got.promptId, got.running, got.sceneId, got.projectId], ["p9", true, "s", "pr"]);
  assert.deepEqual(asked, [["/fun/api/run/left", { client: "me" }]]);
  assert.equal(await leftFor("me", { fetch: answering({}) }), null);
  assert.equal(await leftFor("me", { fetch: answering({}, false) }), null);
  assert.equal(await leftFor("me", { fetch: async () => { throw new TypeError("down"); } }), null);
});
