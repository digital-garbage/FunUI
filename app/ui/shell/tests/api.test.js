import test from "node:test";
import assert from "node:assert/strict";
import { api } from "../api.js";

test("each file is uploaded on its own, and a refused one is named without sinking the rest", async () => {
  const sent = [];
  globalThis.fetch = async (_url, opts) => {
    const name = opts.body.get("file").name;
    sent.push(name);
    return name === "big.mov"
      ? { ok: false, status: 413, json: async () => { throw new Error("not json"); } }
      : { ok: true, status: 200, json: async () => ({ media: [{ id: name }], problems: [] }) };
  };
  const files = ["a.png", "big.mov", "b.png"].map((n) => new File(["x"], n));
  const out = await api.uploadMedia(files);
  assert.deepEqual(sent, ["a.png", "big.mov", "b.png"]);
  assert.deepEqual(out.media.map((m) => m.id), ["a.png", "b.png"]);
  assert.match(out.problems[0], /big\.mov: HTTP 413/);
});

test("upscaleBusy asks the render module's busy route", async () => {
  let seen;
  globalThis.fetch = async (url, opts) => { seen = [url, (opts && opts.method) || "GET"]; return { ok: true, status: 200, json: async () => ({ busy: false }) }; };
  await api.upscaleBusy();
  assert.match(seen[0], /\/api\/m\/render\/upscale_busy$/);
  assert.equal(seen[1], "GET");
});

test("which add-ons the backend has is asked once per connection, an install replaces the answer, and connecting elsewhere asks again", async () => {
  let asked = 0;
  const list = (state) => ({ addons: [{ id: "camera", state }] });
  globalThis.fetch = async (url, opts) => {
    if (opts && opts.method === "POST" && String(url).endsWith("/api/addons")) return { ok: true, status: 200, json: async () => list("installed") };
    if (String(url).endsWith("/api/addons")) { asked++; return { ok: true, status: 200, json: async () => list("available") }; }
    return { ok: true, status: 200, json: async () => ({}) };
  };
  api.forgetKept();
  assert.equal((await api.addons())[0].state, "available");
  await api.addons(); await api.addons();
  assert.equal(asked, 1, "a missing add-on is not probed again each time");
  assert.equal((await api.setAddon("camera", true))[0].state, "installed");
  assert.equal((await api.addons())[0].state, "installed", "the install's answer is what is remembered");
  assert.equal(asked, 1);
  await api.backendConnect({ kind: "url", address: "http://x" });
  await api.addons();
  assert.equal(asked, 2, "a new connection asks again");
});
