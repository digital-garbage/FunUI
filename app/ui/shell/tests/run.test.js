// The run lifecycle, driven without a server.
//
// Everything the outside provides is injected, so these tests exercise the real
// file rather than a mock of it: a fake fetch answers what the app's server
// answers (client/web.py), and messages are the ones it sends (client/runs.py).

import test from "node:test";
import assert from "node:assert/strict";

import { createRun, viewUrl, IDLE, QUEUED, RUNNING, DONE, FAILED, CANCELLED }
  from "../run.js";

const ok = (body) => async () => ({ ok: true, status: 200, json: async () => body });
const refuse = (status, body) => async () => ({ ok: false, status, json: async () => body });

const message = (type, data) => ({ data: JSON.stringify({ type, data }) });
const run_ = (id, state, more = {}) => ({ type: "run", data: { id, state, progress: {}, error: null, outputs: null, ...more } });
const out = (images = [], audio = [], video = []) => ({ images, audio, video });

function runner(fetchImpl, { clientId = "c1" } = {}) {
  const sent = [];
  const record = async (url, init) => {
    sent.push({ url, body: init && init.body ? JSON.parse(init.body) : null });
    return fetchImpl(url, init);
  };
  return { run: createRun({ fetch: record, clientId }), sent };
}

test("queueing a request reports it and keeps the id the server gave", async () => {
  const { run, sent } = runner(ok({ id: "p-1" }));
  const id = await run.start({ manifest_version: 1 });

  assert.equal(id, "p-1");
  assert.equal(run.state.phase, QUEUED);
  assert.equal(run.state.promptId, "p-1");
  assert.equal(sent[0].url, "/fun/api/run");
  assert.deepEqual(sent[0].body.manifest, { manifest_version: 1 });
  assert.equal(sent[0].body.client_id, "c1", "a reload could never find this run again");
});

test("extra rides with the run, so a reload learns where it belongs", async () => {
  const { run, sent } = runner(ok({ id: "p-2" }));
  await run.start({}, { extra: { funui_scene_id: "s1", funui_project_id: "pr1" } });

  assert.deepEqual(sent[0].body.extra, { funui_scene_id: "s1", funui_project_id: "pr1" });
  assert.equal(sent[0].body.client_id, "c1");
});

test("no extra given is no extra sent, not an empty one", async () => {
  const { run, sent } = runner(ok({ id: "p-3" }));
  await run.start({});
  assert.equal("extra" in sent[0].body, false);
});

test("a request the backend refuses fails with its own reason", async () => {
  const { run } = runner(refuse(503, { error: "No backend is connected." }));
  await assert.rejects(() => run.start({}), /No backend/);
  assert.equal(run.state.phase, FAILED);
  assert.match(run.state.error.message, /No backend is connected/);
});

test("a server that cannot be reached says so rather than looking idle", async () => {
  const { run } = runner(async () => { throw new TypeError("Failed to fetch"); });
  await assert.rejects(() => run.start({}), /Failed to fetch/);
  assert.equal(run.state.phase, FAILED);
  assert.match(run.state.error.message, /could not be reached/);
});

test("progress follows the backend's steps", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "running", { progress: { done: 3, total: 8, stage: "sample" } }));
  assert.equal(run.state.phase, RUNNING);
  assert.deepEqual(run.state.progress, { value: 3, max: 8 });
  assert.equal(run.state.node, "sample");
});

test("a finished run shows pictures, videos and sound, kept on this computer", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "done", { outputs: out([{ filename: "a.png" }], [{ filename: "s.wav" }], [{ filename: "v.mp4" }]) }));
  assert.equal(run.state.phase, DONE);
  assert.deepEqual(run.state.images.map((i) => i.filename), ["a.png", "v.mp4"]);
  assert.deepEqual(run.state.audio.map((i) => i.filename), ["s.wav"]);
});

test("done on the backend but not yet on this computer is not shown as done", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "running"));
  run.handle(run_("p-1", "done"));
  assert.equal(run.state.phase, RUNNING);
});

test("another client's run does not drive this one", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-OTHER", "running", { progress: { done: 9, total: 10 } }));
  run.handle(run_("p-OTHER", "done", { outputs: out([{ filename: "theirs.png" }]) }));
  assert.equal(run.state.phase, QUEUED);
  assert.deepEqual(run.state.images, []);
});

test("a failure carries the backend's message", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "failed", { error: { stage: "decode", message: "out of memory" } }));
  assert.equal(run.state.phase, FAILED);
  assert.equal(run.state.error.node, "decode");
  assert.equal(run.state.error.message, "out of memory");
});

test("cancelling asks the server and waits for it to say it stopped", async () => {
  const { run, sent } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "running"));
  await run.cancel();
  assert.equal(sent.at(-1).url, "/fun/api/run/p-1/cancel");
  assert.equal(run.state.phase, RUNNING, "claimed cancelled before the backend said so");
  assert.equal(run.state.stopping, true);
  run.handle(run_("p-1", "cancelled"));
  assert.equal(run.state.stopping, false);
  assert.equal(run.state.phase, CANCELLED);
});

test("cancelling when nothing is running asks the server nothing", async () => {
  const { run, sent } = runner(ok({}));
  assert.equal(await run.cancel(), false);
  assert.equal(sent.length, 0);
});

test("subscribers hear the current state immediately and on every change", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  const seen = [];
  run.subscribe((s) => seen.push(s.phase));
  await run.start({});
  run.handle(run_("p-1", "running"));
  assert.deepEqual(seen.slice(0, 1), [IDLE]);
  assert.ok(seen.includes(QUEUED) && seen.includes(RUNNING));
});

test("a listener that throws does not stop the others", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  let heard = 0;
  run.subscribe(() => { throw new Error("bad listener"); });
  run.subscribe(() => { heard += 1; });
  await run.start({});
  assert.ok(heard >= 2);
});

test("a binary frame and a malformed one leave the socket alone", async () => {
  const events = {};
  const socket = { addEventListener: (type, fn) => { events[type] = fn; } };
  const run = createRun({ fetch: ok({}), clientId: "c1", connect: () => socket });
  run.listen();
  events.message({ data: new Uint8Array([1, 2, 3]) });
  events.message({ data: "{not json" });
  assert.equal(run.state.phase, IDLE);
});

test("socket messages reach the run", async () => {
  const events = {};
  const socket = { addEventListener: (type, fn) => { events[type] = fn; } };
  const run = createRun({ fetch: ok({ id: "p-1" }), clientId: "c1", connect: () => socket });
  await run.start({});
  events.message(message("run", run_("p-1", "running").data));
  assert.equal(run.state.phase, RUNNING);
});

test("viewUrl escapes what goes into it", () => {
  const url = viewUrl({ filename: "a b&c.png", subfolder: "s/1", type: "temp" });
  assert.match(url, /filename=a\+b%26c\.png/);
  assert.match(url, /subfolder=s%2F1/);
  assert.match(url, /type=temp/);
});

// --- while the request is still in flight -----------------------------------

function held() {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const sent = [];
  const fetchImpl = async (url, init) => {
    sent.push({ url, body: init && init.body ? JSON.parse(init.body) : null });
    if (url === "/fun/api/run") {
      await gate;
      return { ok: true, status: 200, json: async () => ({ id: "mine" }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };
  return { run: createRun({ fetch: fetchImpl, clientId: "c1" }), sent, release };
}

test("a stranger's result during the round trip is not adopted as this run's", async () => {
  const { run, release } = held();
  const started = run.start({});
  run.handle(run_("theirs", "done", { outputs: out([{ filename: "not-mine.png" }]) }));
  release();
  await started;
  assert.equal(run.state.phase, QUEUED);
  assert.deepEqual(run.state.images, []);
});

test("this run's own messages during the round trip are not lost", async () => {
  const { run, release } = held();
  const started = run.start({});
  run.handle(run_("mine", "done", { outputs: out([{ filename: "mine.png" }]) }));
  release();
  await started;
  assert.equal(run.state.phase, DONE);
  assert.deepEqual(run.state.images.map((i) => i.filename), ["mine.png"]);
});

test("cancelling before the run has a name sends it once the name is known", async () => {
  const { run, sent, release } = held();
  const started = run.start({});
  await run.cancel();
  assert.equal(sent.filter((s) => s.url.includes("/cancel")).length, 0, "sent with no run to name");
  release();
  await started;
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(sent.filter((s) => s.url.includes("/cancel")).map((s) => s.url), ["/fun/api/run/mine/cancel"]);
});

test("held messages do not grow without bound", async () => {
  const { run, release } = held();
  const started = run.start({});
  for (let i = 0; i < 500; i += 1) run.handle(run_("theirs", "running"));
  release();
  await started;
  assert.equal(run.state.phase, QUEUED, "a flood of other traffic changed this run");
});

// --- reattaching after a reload ---------------------------------------------

test("adopting a run already in flight picks up its progress and result", async () => {
  const { run } = runner(ok({}));
  run.adopt("p9");
  run.handle(run_("p9", "running", { progress: { done: 1, total: 4 } }));
  assert.deepEqual(run.state.progress, { value: 1, max: 4 });
  run.handle(run_("p9", "done", { outputs: out([{ filename: "r.png" }]) }));
  assert.equal(run.state.phase, DONE);
});

test("adopting nothing does nothing", () => {
  const { run } = runner(ok({}));
  assert.equal(run.adopt(null), false);
  assert.equal(run.state.phase, IDLE);
});

test("an adopted run can be cancelled by its own id", async () => {
  const { run, sent } = runner(ok({ cancelled: false }));
  run.adopt("p9");
  await run.cancel();
  assert.equal(sent.at(-1).url, "/fun/api/run/p9/cancel");
});

test("messages arriving before a page has any run of its own are kept", () => {
  const { run } = runner(ok({}));
  run.handle(run_("p9", "done", { outputs: out([{ filename: "early.png" }]) }));
  assert.deepEqual(run.seen(), ["p9"]);
  run.adopt("p9");
  assert.equal(run.state.phase, DONE);
});

test("what was seen while idle does not become somebody else's run", () => {
  const { run } = runner(ok({}));
  run.handle(run_("p9", "done", { outputs: out([{ filename: "x.png" }]) }));
  assert.equal(run.state.phase, IDLE);
});

test("a cancelled waiting run does not sit at Queued forever", async () => {
  const { run } = runner(async (url) => ({ ok: true, status: 200,
    json: async () => (url.endsWith("/cancel") ? { cancelled: true } : { id: "p-1" }) }));
  await run.start({});
  await run.cancel();
  assert.equal(run.state.phase, CANCELLED);
});

test("a running run is still left to the socket to declare stopped", async () => {
  const { run } = runner(async (url) => ({ ok: true, status: 200,
    json: async () => (url.endsWith("/cancel") ? { cancelled: true } : { id: "p-1" }) }));
  await run.start({});
  run.handle(run_("p-1", "running"));
  await run.cancel();
  assert.equal(run.state.phase, RUNNING);
});

test("a cancel the server says did nothing does not claim it did", async () => {
  const { run } = runner(async (url) => ({ ok: true, status: 200,
    json: async () => (url.endsWith("/cancel") ? { cancelled: false } : { id: "p-1" }) }));
  await run.start({});
  await run.cancel();
  assert.equal(run.state.phase, QUEUED);
});

test("a run adopted while it is still waiting its turn says Queued, not Working", () => {
  const { run } = runner(ok({}));
  run.adopt("p9", { running: false });
  assert.equal(run.state.phase, QUEUED);
});

test("a run whose finish was missed is read from its record", async () => {
  const record = { id: "p9", state: "done", outputs: out([], [], [{ filename: "late.mp4" }]) };
  const { run } = runner(async (url) => ({ ok: true, status: 200, json: async () => (url === "/fun/api/run/p9" ? record : {}) }));
  run.adopt("p9");
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(run.state.phase, DONE);
  assert.deepEqual(run.state.images.map((i) => i.filename), ["late.mp4"]);
});

test("a missed failure is read from its record with the backend's reason", async () => {
  const record = { id: "p9", state: "failed", error: { stage: "decode", message: "disk full" } };
  const { run } = runner(async (url) => ({ ok: true, status: 200, json: async () => (url === "/fun/api/run/p9" ? record : {}) }));
  run.adopt("p9");
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([run.state.phase, run.state.error.node, run.state.error.message], ["failed", "decode", "disk full"]);
});

test("a failed run keeps the module the backend named, so the screens can say where it failed", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "failed", { error: { stage: "load", module: "compile_model", message: "no Triton" } }));
  assert.equal(run.state.error.module, "compile_model");
  assert.deepEqual([run.state.error.held, run.state.images], [false, []]);
});

test("a failed run that finished a part of its video brings it", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  run.handle(run_("p-1", "failed", { error: { message: "out of memory", held: true }, outputs: out([], [], [{ filename: "w.mp4" }]) }));
  assert.equal(run.state.phase, FAILED);
  assert.equal(run.state.images[0].filename, "w.mp4");
  assert.equal(run.state.error.held, true);
});

test("a run still going stays as it is", async () => {
  const { run } = runner(ok({ id: "p9", state: "running", progress: {} }));
  run.adopt("p9");
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(run.state.phase, "running");
});

test("a question a module asks while the run waits is shown, and goes when it is answered or the run ends", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({ manifest_version: 1 });
  run.handle(run_("p-1", "running", { briefing: { id: "7", question: "Which room?" } }));
  assert.deepEqual(run.state.briefing, { id: "7", question: "Which room?" });
  run.handle(run_("p-1", "running", { briefing: { id: "7", question: "Which room?" } }));      // the same question again: nothing new
  run.handle(run_("p-1", "running", { briefing: null }));
  assert.equal(run.state.briefing, null);
  run.handle(run_("p-1", "running", { briefing: { id: "8", question: "And the hour?" } }));
  run.handle(run_("p-1", "failed", { error: { message: "stopped" }, briefing: { id: "8", question: "And the hour?" } }));
  assert.equal(run.state.briefing, null, "a run that ended asks nothing");
});

test("a growing video shows up while the run goes, changes only when its number does, and is gone at the end", async () => {
  const { run } = runner(ok({ id: "p-1" }));
  await run.start({});
  const heard = [];
  run.subscribe((s) => heard.push(s.live && s.live.n));
  const live = (n, frames) => ({ live: { filename: "p-1-live.mp4", type: "temp", n, frames, total: 100 } });
  run.handle(run_("p-1", "running", live(1, 20)));
  assert.equal(run.state.live.frames, 20);
  run.handle(run_("p-1", "running", { ...live(1, 20), progress: { done: 1, total: 4 } }));
  assert.equal(heard.filter((n) => n === 1).length, 2, "the same copy is not announced as a new one (the progress tick is)");
  run.handle(run_("p-1", "running", live(2, 40)));
  assert.equal(run.state.live.n, 2);
  run.handle(run_("p-1", "done", { outputs: out([], [], [{ filename: "v.mp4" }]) }));
  assert.equal(run.state.live, null);
  assert.deepEqual(run.state.images.map((i) => i.filename), ["v.mp4"]);
});

test("the server hears once that this page has the end of its run, and nothing of a stranger's", async () => {
  const { run, sent } = runner(ok({ id: "p-1" }));
  const told = () => sent.filter((s) => s.url.endsWith("/told")).map((s) => s.url);
  await run.start({});
  run.handle(run_("p-1", "running"));
  run.handle(run_("other", "done", { outputs: out() }));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(told(), []);
  run.handle(run_("p-1", "done", { outputs: out([], [], [{ filename: "a.mp4" }]) }));
  run.handle(run_("p-1", "done", { outputs: out([], [], [{ filename: "a.mp4" }]) }));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(told(), ["/fun/api/run/p-1/told"]);
});
