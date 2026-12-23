import test from "node:test";
import assert from "node:assert/strict";
import { merge } from "../merge.js";

const base = { name: "A", video: { width: 640, height: 480 }, scenes: [{ id: "a", text: "one", references: ["x"] }, { id: "b", text: "two", references: [] }] };
const copy = (fn) => { const d = JSON.parse(JSON.stringify(base)); fn(d); return d; };

test("changes in different places are all kept", () => {
  const out = merge(base, copy((d) => { d.scenes[0].text = "mine"; d.video.width = 768; }), copy((d) => { d.scenes[1].text = "theirs"; d.video.height = 512; d.scenes[0].references.push("y"); }));
  assert.deepEqual(out, { name: "A", video: { width: 768, height: 512 }, scenes: [{ id: "a", text: "mine", references: ["x", "y"] }, { id: "b", text: "theirs", references: [] }] });
});

test("the same value changed twice: the one on this screen stands", () => {
  assert.equal(merge(base, copy((d) => { d.name = "M"; }), copy((d) => { d.name = "T"; })).name, "M");
});

test("scenes added on both sides are both there, each behind its neighbour", () => {
  const out = merge(base, copy((d) => { d.scenes.splice(1, 0, { id: "m", text: "" }); }), copy((d) => { d.scenes.push({ id: "t", text: "" }); }));
  assert.deepEqual(out.scenes.map((s) => s.id), ["a", "m", "b", "t"]);
});

test("a removed scene stays removed, but one the other window worked on since is kept", () => {
  const without = copy((d) => { d.scenes.pop(); });
  assert.deepEqual(merge(base, without, copy((d) => { d.name = "T"; })).scenes.map((s) => s.id), ["a"]);
  assert.deepEqual(merge(base, copy((d) => { d.name = "M"; }), without).scenes.map((s) => s.id), ["a"]);
  assert.deepEqual(merge(base, without, copy((d) => { d.scenes[1].text = "more"; })).scenes.map((s) => s.text), ["one", "more"]);
});

test("a new order is kept beside the other window's text", () => {
  const out = merge(base, copy((d) => { d.scenes.reverse(); }), copy((d) => { d.scenes[0].text = "T"; }));
  assert.deepEqual(out.scenes.map((s) => [s.id, s.text]), [["b", "two"], ["a", "T"]]);
});

test("lists of numbers are one value", () => {
  assert.deepEqual(merge({ v: [1, 2] }, { v: [3, 2] }, { v: [1, 4] }), { v: [3, 2] });
});
