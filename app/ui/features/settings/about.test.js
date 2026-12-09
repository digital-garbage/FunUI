import test from "node:test";
import assert from "node:assert/strict";
import { graphicsRows } from "./about.js";

test("every device is listed, named as a job is sent to it", () => {
  const rows = graphicsRows({ gpus: [{ device: "cuda:0", name: "RTX 5090", vram_gb: 31.4, capability: "sm_120" }, { device: "cuda:1", name: "RTX 5090", vram_gb: 31.4, capability: "sm_120" }] });
  assert.deepEqual(rows, [["cuda:0", "RTX 5090 · 31.4 GB · sm_120"], ["cuda:1", "RTX 5090 · 31.4 GB · sm_120"]]);
});

test("one card is just Graphics, and no card says what runs instead", () => {
  assert.deepEqual(graphicsRows({ gpus: [{ name: "RTX PRO 6000", vram_gb: 95 }] }), [["Graphics", "RTX PRO 6000 · 95 GB"]]);
  assert.deepEqual(graphicsRows({ gpus: [], mps: true }), [["Graphics", "Apple GPU (MPS)"]]);
  assert.deepEqual(graphicsRows({ gpus: [] }), [["Graphics", "CPU only"]]);
  assert.deepEqual(graphicsRows(null), [["Graphics", "CPU only"]]);
});

test("the machine is asked once, and again only after a failure or a forget", async () => {
  const { machine, forgetSystem } = await import("./about.js");
  forgetSystem();
  let calls = 0;
  const api = { system: async () => { calls++; return { gpus: [] }; } };
  await machine(api); await machine(api);
  assert.equal(calls, 1);
  forgetSystem(); await machine(api);
  assert.equal(calls, 2);
  forgetSystem();
  const bad = { system: async () => { calls++; throw new Error("down"); } };
  assert.equal(await machine(bad), null);
  await machine(api);                                    // a failed look is not kept
  assert.equal(calls, 4);
});
