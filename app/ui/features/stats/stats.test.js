import test from "node:test";
import assert from "node:assert/strict";
import { describe } from "./index.js";

test("the chip names CPU, RAM against the limit, GPU and VRAM", () => {
  const d = describe({ cpu: 12.4, ram: { used_gb: 41.2, total_gb: 42.7, of: "container" }, gpu: { util: 87, vram_used_gb: 80.2, vram_total_gb: 95.6 } });
  assert.equal(d.text, "CPU 12% · RAM 41.2/42.7 GB · GPU 87% · VRAM 80.2/95.6 GB");
  assert.equal(d.tone, "danger", "RAM at 96% of its limit");
  assert.match(d.title, /own limit/);
});

test("a machine without a card shows what it has, and an empty answer shows nothing", () => {
  assert.equal(describe({ cpu: 3, ram: { used_gb: 4, total_gb: 16, of: "machine" }, gpu: {} }).text, "CPU 3% · RAM 4/16 GB");
  assert.equal(describe({ ram: {}, gpu: {} }), null);
  assert.equal(describe(null), null);
});

test("room to spare is neutral, getting full is a warning", () => {
  assert.equal(describe({ ram: { used_gb: 10, total_gb: 40 }, gpu: {} }).tone, "neutral");
  assert.equal(describe({ ram: { used_gb: 36, total_gb: 40 }, gpu: {} }).tone, "warn");
});
