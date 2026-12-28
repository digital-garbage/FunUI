import test from "node:test";
import assert from "node:assert/strict";
import { applyStory, applyUnsplitStory, clash, joinStory, match, shownStory, storyRoots } from "../story.js";

const proj = () => ({ scenes: [{ id: "a", text: "one" }, { id: "b", text: "two" }, { id: "v", text: "", excluded: true }, { id: "c", text: "three" }], scene_renders: {} });
const texts = (p) => p.scenes.map((s) => `${s.id}:${s.text}`);

test("the story is the scenes' texts with the marker between them; left-out scenes are not in it", () => {
  const p = proj(); p.scenes[3].excluded = true;
  assert.deepEqual(storyRoots(p).map((s) => s.id), ["a", "b"]);
  assert.equal(joinStory(p, "qcut"), "one\nqcut\ntwo");
});

test("match: exact text pins a scene through a reorder; the rest take the leftovers in order", () => {
  assert.deepEqual(match(["three", "one", "new"], ["one", "two", "three"]), [2, 0, 1]);
  assert.deepEqual(match(["x", "two"], ["one", "two"]), [0, 1]);
  assert.deepEqual(match(["a", "b", "c"], ["a"]), [0, -1, -1]);
});

test("editing a scene's words keeps the scene (its id, so its render and anchor)", () => {
  const p = proj();
  assert.equal(applyStory(p, ["one!", "two", "three"]), true);
  assert.deepEqual(texts(p), ["a:one!", "b:two", "v:", "c:three"]);
});

test("a dropped part removes its scene", () => {
  const p = proj(); p.scene_renders.b = { media: { filename: "b.mp4" } };
  assert.equal(applyStory(p, ["one", "three"]), true);
  assert.deepEqual(texts(p), ["a:one", "v:", "c:three"]);
});

test("a part nothing owns becomes a new scene at the end of the story", () => {
  const p = proj();
  assert.equal(applyStory(p, ["one", "two", "three", "four"]), true);
  assert.deepEqual(p.scenes.map((s) => s.text), ["one", "two", "", "three", "four"]);
});

test("a part with new words takes over the leftover scene in place, so its render and anchor are kept", () => {
  const p = proj();
  applyStory(p, ["one", "extra", "three"]);
  assert.deepEqual(texts(p), ["a:one", "b:extra", "v:", "c:three"]);
});

test("a reordered story reorders the plan; an unchanged story changes nothing", () => {
  const p = proj();
  assert.equal(applyStory(p, ["three", "one", "two"]), true);
  assert.deepEqual(p.scenes.map((s) => s.id), ["c", "a", "v", "b"]);       // the left-out scene keeps its slot
  const q = proj();
  assert.equal(applyStory(q, ["one", "two", "three"]), false);
});

test("an empty split changes nothing", () => assert.equal(applyStory(proj(), []), false));

test("an emptied box does not delete the scenes", () => {
  const p = proj(), before = JSON.stringify(p);
  assert.equal(applyStory(p, [""]), false);
  assert.equal(JSON.stringify(p), before);
});

test("with cut words configured, a line-break-only edit stays in the scene", () => {
  const p = proj();
  p.scenes[0].text = "red fox";
  assert.equal(applyStory(p, ["red\nfox", "two", "three"]), true);
  assert.equal(p.scenes[0].id, "a");
  assert.equal(p.scenes[0].text, "red\nfox");
});

test("clash finds a scene whose own text contains a cut word", () => {
  const p = proj(); p.scenes[1].text = "a quick qcut to b";
  assert.equal(clash(p, ["qcut"]).id, "b");
  assert.equal(clash(p, ["other"]), null);
  p.scenes[1].text = "a next\nshot b";
  assert.equal(clash(p, ["next shot"]), null);
});

test("new scenes go where the story puts them, not at the end", () => {
  const p = { scenes: [{ id: "b", text: "two" }], scene_renders: {} };
  applyStory(p, ["one", "two", "three", "four"]);
  assert.deepEqual(p.scenes.map((s) => s.text), ["one", "two", "three", "four"]);
});

test("a first scene typed gradually stays first (cut word added, then the second scene)", () => {
  const p = { scenes: [{ id: "a", text: "one" }], scene_renders: {} };
  applyStory(p, ["one", ""]);
  applyStory(p, ["one", "two"]);
  applyStory(p, ["one", "two", "three"]);
  assert.deepEqual(p.scenes.map((x) => x.text), ["one", "two", "three"]);
});

test("scenes are followed by id: edited AND moved scenes keep their render and anchor", () => {
  const p = { scenes: [{ id: "a", text: "a red fox runs through snow" }, { id: "b", text: "a blue boat drifts on a calm lake" }], scene_renders: { a: { media: { filename: "a.mp4" } }, b: { media: { filename: "b.mp4" } } } };
  const shown = shownStory(p);
  assert.equal(applyStory(p, ["a blue boat sails on a calm lake at dusk", "a red fox leaps through deep snow"], shown), true);
  assert.deepEqual(p.scenes.map((s) => s.id), ["b", "a"]);
  assert.equal(p.scenes[0].text, "a blue boat sails on a calm lake at dusk");
});

test("two scenes with the same words stay two scenes with their own ids; a changed neighbour does not shift them", () => {
  const p = { scenes: [{ id: "a", text: "same" }, { id: "b", text: "same" }, { id: "c", text: "other" }], scene_renders: {} };
  assert.equal(applyStory(p, ["same", "same", "other words entirely"], shownStory(p)), true);
  assert.deepEqual(p.scenes.map((s) => `${s.id}:${s.text}`), ["a:same", "b:same", "c:other words entirely"]);
});

test("the shown list, not the plan, decides who a part is when the plan moved meanwhile", () => {
  const p = proj();
  const shown = shownStory(p);
  p.scenes = [p.scenes[1], p.scenes[0], p.scenes[2], p.scenes[3]];       // reordered elsewhere
  applyStory(p, ["one!", "two", "three"], shown);
  assert.deepEqual(Object.fromEntries(p.scenes.map((s) => [s.id, s.text])), { a: "one!", b: "two", v: "", c: "three" });       // the ids keep their words; the order is what the box showed
});


test("with no cut words editing leaves other scenes intact", () => {
  const p = { scenes: [{ id: "a", text: "first" }, { id: "b", text: "second" }] };
  assert.equal(joinStory(p, ""), "first");
  assert.equal(applyUnsplitStory(p, "first\n\nmore"), true);
  assert.deepEqual(p.scenes.map((s) => s.text), ["first\n\nmore", "second"]);
});

test("an older box leaves alone what another window wrote, now and at its next keystroke", () => {
  const sc = (id, text) => ({ id, text, source: { type: "carry" }, excluded: false, frames_mode: "project", fps_mode: "project" });
  const p = { scenes: [sc("A", "fox, golden hour"), sc("B", "aurora"), sc("C", "from the other window")], scene_renders: { C: { media: {} } } };
  const said = () => p.scenes.map((s) => [s.id, s.text]);
  let shown = [{ id: "A", text: "fox" }, { id: "B", text: "aurora" }];
  for (const typed of ["aurora, green", "aurora, green and blue"]) {
    const seen = [];
    applyStory(p, ["fox", typed], shown, seen);
    shown = seen;
    assert.deepEqual(said(), [["A", "fox, golden hour"], ["B", typed], ["C", "from the other window"]]);
  }
  assert.ok(p.scene_renders.C);
  applyStory(p, ["fox"], shown);                    // a scene the box did show is still removed by its person
  assert.deepEqual(said().map(([id]) => id), ["A", "C"]);
});

test("an emptied box empties the prompts it showed and keeps every scene", async () => {
  const { clearStory } = await import("../story.js");
  const p = proj(), shown = shownStory(p), seen = [];
  p.scenes.push({ id: "n", text: "added in another window" });
  assert.equal(clearStory(p, shown, seen), 3);
  assert.deepEqual(texts(p), ["a:", "b:", "v:", "c:", "n:added in another window"]);
  assert.deepEqual(seen, [{ id: "a", text: "" }, { id: "b", text: "" }, { id: "c", text: "" }]);
  assert.equal(clearStory(p, seen, []), 0);
});
