import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let warn, reset;
test.before(async () => { setupDom(); warn = (await import("./warn.js")).default; reset = (await import("../../composer/elements/notice.js"))._resetNotices; });
test.after(() => teardownDom());
test.beforeEach(() => reset());

// A warning is an entry of the corner card: shown while it is in the document (hidden = not there), its sentence, its action button.
const chipFor = (re) => {
  const entry = () => [...document.querySelectorAll(".cx-notice")].find((n) => re.test(n.querySelector(".cx-notice-title").textContent));
  return { get hidden() { return !entry(); }, get title() { const e = entry(); return e ? e.querySelector(".cx-notice-text").textContent : ""; }, click() { entry().querySelector(".cx-notice-actions button").click(); } };
};

const chip = () => chipFor(/No Taste key/);

test("the No Taste key chip shows only while a learning feature is on and the key is empty", () => {
  const taste = { id: "taste" };
  let values = { taste: { key: "" } }, learning = true, listener;
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({ taste }), activeModules: () => [taste],
    useful: (m) => m === taste && learning, currentValues: () => values, subscribe: (fn) => { listener = fn; return () => {}; } };
  const host = document.createElement("div");
  warn.setup({ host, app: { pipeline } });
  assert.equal(chip().hidden, false, "learning on, no key: said");
  values = { taste: { key: "  portraits " } }; listener();
  assert.equal(chip().hidden, true, "a key is set");
  values = { taste: { key: "" } }; learning = false; listener();
  assert.equal(chip().hidden, true, "nothing learns, so a missing key changes nothing");
});

test("the two-sparse-attentions chip shows only when SLA and a native sparse node are both in the pipeline", () => {
  let slots = [{ id: "loader", node: "FunUILoader", inputs: { sla: true } }, { id: "sa", node: "BlockSparseAttention", inputs: {} }];
  let listener;
  const pipeline = { slots: () => slots, allOff: () => false, modulesById: () => ({}), activeModules: () => [], useful: () => false,
    currentValues: () => ({}), subscribe: (fn) => { listener = fn; return () => {}; } };
  const host = document.createElement("div");
  warn.setup({ host, app: { pipeline } });
  const twice = () => chipFor(/Two sparse attentions/);
  assert.equal(twice().hidden, false, "both present: said");
  slots = [{ id: "loader", node: "FunUILoader", inputs: { sla: false } }, { id: "sa", node: "BlockSparseAttention", inputs: {} }];
  listener();
  assert.equal(twice().hidden, true, "SLA off: the native node alone is not a clash");
});

test("the slow-torch chip shows the server's sentence when this build runs int8 slowly, and stays hidden otherwise", async () => {
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({}), activeModules: () => [], useful: () => false,
    currentValues: () => ({}), subscribe: () => () => {} };
  const slowChip = (host) => chipFor(/Slow torch/);
  const tick = () => new Promise((r) => setTimeout(r, 0));
  let host = document.createElement("div");
  warn.setup({ host, app: { pipeline, api: { torchBuild: async () => ({ slow_int8: "torch is built for CUDA 12.8: reinstall" }) } } });
  await tick();
  assert.equal(slowChip(host).hidden, false);
  assert.match(slowChip(host).title, /CUDA 12\.8/);
  let asked = null;
  reset();
  host = document.createElement("div");
  warn.setup({ host, app: { pipeline, maintenance: { cuda13: (why) => { asked = why; } }, api: { torchBuild: async () => ({ slow_int8: "torch is built for CUDA 12.8: reinstall" }) } } });
  await tick();
  slowChip(host).click();
  assert.match(asked, /CUDA 12\.8/, "the chip offers the switch, with the reason");
  reset();
  host = document.createElement("div");
  warn.setup({ host, app: { pipeline, api: { torchBuild: async () => ({ slow_int8: null }) } } });
  await tick();
  assert.equal(slowChip(host).hidden, true, "a good build says nothing");
  reset();
  host = document.createElement("div");
  warn.setup({ host, app: { pipeline, api: { torchBuild: async () => { throw new Error("offline"); } } } });
  await tick();
  assert.equal(slowChip(host).hidden, true, "an unreadable build is not a claim");
});

test("the slow-torch warning is asked again until the backend answers, not once at page load", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({}), activeModules: () => [], useful: () => false,
    currentValues: () => ({}), subscribe: () => () => {} };
  const flush = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };
  let calls = 0;
  const host = document.createElement("div");
  const stop = warn.setup({ host, app: { pipeline, api: { torchBuild: async () => { calls += 1; if (calls < 3) throw new Error("backend not up"); return { slow_int8: "torch is built for CUDA 12.8: reinstall" }; } } } });
  const chip = () => chipFor(/Slow torch/);
  await flush();
  assert.equal(chip().hidden, true);
  t.mock.timers.tick(5000); await flush();
  t.mock.timers.tick(10000); await flush();
  assert.equal(calls, 3);
  assert.equal(chip().hidden, false, "shown as soon as the backend answered, with no reload");
  stop();
});

test("the rougher-camera chip shows only while shot camera is active and the camera add-on is not installed", async () => {
  const cam = { id: "conditioning_shot_camera" };
  let active = [cam], listener;
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({ conditioning_shot_camera: cam }), activeModules: () => active,
    useful: () => false, currentValues: () => ({}), subscribe: (fn) => { listener = fn; return () => {}; } };
  const rough = (host) => chipFor(/Camera targets rougher/);
  const tick = () => new Promise((r) => setTimeout(r, 0));
  let state = "available";
  const host = document.createElement("div");
  let opened = null;
  warn.setup({ host, app: { pipeline, openSettings: (id) => { opened = id; }, api: { addons: async () => [{ id: "camera", state }] } } });
  await tick();
  assert.equal(rough(host).hidden, false, "camera on, spaCy absent: said");
  rough(host).click();
  assert.equal(opened, "modules");
  state = "installed"; listener(); await tick();
  assert.equal(rough(host).hidden, true, "spaCy installed and on");
  state = "disabled"; listener(); await tick();
  assert.equal(rough(host).hidden, false, "spaCy installed but switched off");
  active = []; listener(); await tick();
  assert.equal(rough(host).hidden, true, "shot camera not in use: nothing to say");
});

test("the PTD chip names what else is on, and only while PTD itself is on", () => {
  const ptd = { id: "few_step", title: "Few-step" }, sharp = { id: "sharpness", title: "Sharpness" };
  let values = { few_step: { enabled: true, mode: "ptd" }, sharpness: { enabled: true } }, slots = [{ id: "m", node: "L", inputs: { sla: true } }], listener;
  const pipeline = { slots: () => slots, allOff: () => false, modulesById: () => ({ few_step: ptd }), activeModules: () => [ptd, sharp],
    useful: () => true, currentValues: () => values, subscribe: (fn) => { listener = fn; return () => {}; } };
  const host = document.createElement("div");
  warn.setup({ host, app: { pipeline } });
  const chipOf = () => chipFor(/PTD with other/);
  assert.equal(chipOf().hidden, false);
  assert.match(chipOf().title, /SLA attention, Sharpness/);
  values = { few_step: { enabled: true, mode: "ptd" }, sharpness: { enabled: false } }; slots = []; listener();
  assert.equal(chipOf().hidden, true, "nothing else on");
  values = { few_step: { enabled: false, mode: "ptd" }, sharpness: { enabled: true } }; listener();
  assert.equal(chipOf().hidden, true, "PTD off: no clash to name");
  values = { few_step: { enabled: true, mode: "anyflow" }, sharpness: { enabled: true } }; listener();
  assert.equal(chipOf().hidden, true, "another few-step kind: the warning is about PTD only");
});

test("an unreadable card is asked about again, and the chip shows once the build can be read", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({}), activeModules: () => [], useful: () => false,
    currentValues: () => ({}), subscribe: () => () => {} };
  const flush = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };
  let calls = 0;
  const host = document.createElement("div");
  const stop = warn.setup({ host, app: { pipeline, api: { torchBuild: async () => { calls += 1; return calls < 2 ? { slow_int8: null, unread: true } : { slow_int8: "torch is built for CUDA 12.8", unread: false }; } } } });
  const chip = () => chipFor(/Slow torch/);
  await flush();
  assert.equal(chip().hidden, true);
  t.mock.timers.tick(5000); await flush();
  assert.equal(calls, 2);
  assert.equal(chip().hidden, false);
  stop();
});

test("the mixed chip shows only while Few-step and Two stages are both on", () => {
  const fs = { id: "few_step" }, ts = { id: "two_stage" };
  let values = { few_step: { enabled: true }, two_stage: { enabled: true } }, listener;
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({ few_step: fs, two_stage: ts }), activeModules: () => [fs, ts],
    useful: () => true, currentValues: () => values, subscribe: (fn) => { listener = fn; return () => {}; } };
  const host = document.createElement("div");
  warn.setup({ host, app: { pipeline, api: {} } });
  const mixed = () => chipFor(/Few-step with Two stages/);
  assert.equal(mixed().hidden, false);
  values = { few_step: { enabled: true }, two_stage: { enabled: false } }; listener();
  assert.equal(mixed().hidden, true);
});

test("the other-code chip shows the backend's sentence while it lags, and a click asks to switch it", async () => {
  const pipeline = { slots: () => [], allOff: () => false, modulesById: () => ({}), activeModules: () => [], useful: () => false, currentValues: () => ({}) };
  let lag = { behind: true, say: "The backend is on stable, this app on milestone." }, asked = null;
  const host = document.createElement("div");
  const off = warn.setup({ host, app: { pipeline, api: { gitBackend: async () => lag }, maintenance: { alignBackend: (say) => { asked = say; } } } });
  await new Promise((r) => setTimeout(r, 0));
  const other = chipFor(/Backend on other code/);
  assert.equal(other.hidden, false);
  assert.equal(other.title, lag.say);
  other.click();
  assert.equal(asked, lag.say, "the click hands the sentence to the confirm step; nothing moves before it");
  if (typeof off === "function") off();
});
