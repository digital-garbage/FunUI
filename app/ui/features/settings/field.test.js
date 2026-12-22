import test from "node:test";
import assert from "node:assert/strict";
import { clampBlocks } from "./field.js";

test("a block list is held to the model's blocks", () => {
  assert.equal(clampBlocks("2-10,29-46", 48), "2-10,29-46");
  assert.equal(clampBlocks("2-10,29-46", 40), "2-10,29-39");
  assert.equal(clampBlocks("43-44", 40), "");
  assert.equal(clampBlocks("5,50,60-70,38-45", 40), "5,38-39");
  assert.equal(clampBlocks("30-20", 25), "20-24");
});

test("nothing is changed when the count is unknown, and odd entries are left for the module to say", () => {
  assert.equal(clampBlocks("2-99", null), "2-99");
  assert.equal(clampBlocks("2-99", 0), "2-99");
  assert.equal(clampBlocks("x, 3", 10), "x,3");
});

test("a fine step shows all its decimals, and a typed value is what the setting gets", async () => {
  const { setupDom } = await import("../../composer/tests/_dom.js");
  const { fire } = await import("../../composer/tests/_dom.js");
  setupDom();
  const { settingRow } = await import("./field.js");
  const got = [];
  const spec = { type: "float", default: 0.005, min: 0.0005, max: 0.2, step: 0.0005, label: "Growth tolerance" };
  const row = settingRow("two_stage", "c2s_delta", spec, { two_stage: {} }, (id, n, v) => got.push(v));
  const field = (row.node || row).querySelector(".cx-readout");
  assert.equal(field.value, "0.0050");
  field.value = "0.05"; fire(field, "change");
  assert.deepEqual(got, [0.05]);
  assert.equal(field.value, "0.0500");
});

test("a setting capped by a sibling ends its slider at the sibling's value", async () => {
  const { setupDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  const { settingRow } = await import("./field.js");
  const spec = { type: "int", default: 0, min: 0, max: 128, max_from: "chunk", max_from_default: 5, ui: "slider", label: "Tail" };
  const range = (values) => (settingRow("streaming", "tail", spec, values, () => {}).node || settingRow("streaming", "tail", spec, values, () => {})).querySelector("input[type=range]");
  assert.equal(range({ streaming: { chunk: 60 } }).max, "60");
  assert.equal(range({ streaming: {} }).max, "5");
});

test("a choice whose options are numbers is stored as that number, not as the select's text", async () => {
  const { setupDom, fire } = await import("../../composer/tests/_dom.js");
  setupDom();
  const { settingRow } = await import("./field.js");
  const got = [];
  const spec = { type: "enum", default: 1, label: "How many", options: [{ value: 1, label: "1" }, { value: 2, label: "2" }, { value: 8, label: "8" }] };
  const row = settingRow("lora", "count", spec, { lora: {} }, (id, n, v) => got.push(v));
  const select = (row.node || row).querySelector("select");
  select.value = "2"; fire(select, "change");
  assert.deepEqual(got, [2]);
});

test("a file setting offers Choose file, keeps the file with the media and stores media:<id>", async () => {
  const { chooser } = await import("./field.js");
  const sent = [];
  const app = { dom: { pickFile: async () => ({ name: "m.png" }) }, api: { uploadMedia: async (f) => { sent.push(f); return { media: [{ id: "abc" }], problems: [] }; } } };
  assert.equal(await chooser(app)("image/*"), "media:abc");
  assert.equal(sent.length, 1);
  assert.equal(await chooser({ dom: { pickFile: async () => null }, api: {} })(), null);
  await assert.rejects(chooser({ dom: { pickFile: async () => ({}) }, api: { uploadMedia: async () => ({ media: [], problems: ["too big"] }) } })(), /too big/);
});

test("the chunk length says how many seconds of video its latent frames make", async () => {
  const { setupDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  const { settingRow } = await import("./field.js");
  const spec = { type: "int", default: 5, min: 2, max: 128, ui: "slider", label: "Chunk length (latent frames)", estimate: "latent_seconds" };
  const text = (value) => { const row = settingRow("streaming", "chunk", spec, { streaming: { chunk: value } }, () => {}); return [...(row.node || row).querySelectorAll("input")].map((i) => i.value).join(" "); };
  assert.match(text(5), /≈ 0\.7 s/);
  assert.match(text(10), /≈ 1\.4 s/);
});

test("the chunk length readout counts a part block like the sampler does", async () => {
  const { setupDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  const { settingRow } = await import("./field.js");
  const spec = { type: "int", default: 5, min: 2, max: 128, label: "Chunk", ui: "slider", estimate: "latent_seconds" };
  const text = (n) => { const r = settingRow("streaming", "chunk", spec, { streaming: { chunk: n } }, () => {}); return (r.node || r).querySelector(".cx-readout").value; };
  assert.match(text(5), /0\.7 s/);
  assert.match(text(2), /0\.2 s/);          // 2 latent frames: 1 + 4 video frames
  assert.match(text(6), /0\.8 s/);          // 6: a block of 17 and one latent frame of 1
});

test("a setting whose switch is off stays in its place, greyed; one of another mode is left out", async () => {
  const { settingsShown } = await import("./field.js");
  const on = { enabled: true };
  const settings = { enabled: { type: "bool", default: false }, mode: { type: "enum", default: "a", when: on }, mine: { type: "bool", default: false, when: { ...on, mode: "a" } },
    deep: { type: "int", default: 1, when: { ...on, mode: "a", mine: true } }, other: { type: "int", default: 1, when: { ...on, mode: "b" } }, always: { type: "int", default: 1, when: on } };
  const seen = (values, off) => settingsShown({ m: values }, "m", settings, off).map(([name, spec]) => (spec.disabled ? `(${name})` : name)).join(" ");
  assert.equal(seen({}), "enabled (mode) (mine) (deep) (always)", "switched off: all of it can still be read");
  assert.equal(seen({ enabled: true }), "enabled mode mine (deep) always");
  assert.equal(seen({ enabled: true, mode: "b" }), "enabled mode other always");
  assert.equal(seen({ enabled: true, mine: true }, true), "(enabled) (mode) (mine) (deep) (always)", "the whole module is left out of the run");
  assert.deepEqual(settingsShown({ m: { enabled: true, mine: true } }, "m", settings).filter(([, spec]) => spec.under).map(([name]) => name), ["mode", "deep"], "only what belongs to a switch, and the first setting after the module's own, sits under it without a line");
});
