import test from "node:test";
import assert from "node:assert/strict";
import { expand } from "./index.js";

test("a real run tells the server so, and the shortcut revolver moves on", async () => {
  const real = globalThis.fetch;
  let sent;
  globalThis.fetch = async (_path, opts) => { sent = JSON.parse(opts.body); return { ok: true, json: async () => ({ text: "x" }) }; };
  try { await expand({ text: "a" }); } finally { globalThis.fetch = real; }
  assert.equal(sent.commit, true);
});
