import test from "node:test";
import assert from "node:assert/strict";
import { analyze, byHabit, drawn, liking, presentIn } from "../habits.js";

const lib = [
  { name: "rain", triggers: ["rain"], category: "weather" }, { name: "fog", triggers: ["fog"], category: "weather" },
  { name: "dolly", triggers: ["dolly in"], category: "camera" }, { name: "off", triggers: ["zoom"], category: "camera", enabled: false }, { name: "x", triggers: [], category: "none" },
];

test("a trigger counts only as a whole token", () => {
  assert.deepEqual(presentIn(lib, "a train in the rain").map((s) => s.name), ["rain"]);
  assert.deepEqual(presentIn(lib, "constraint").map((s) => s.name), []);
  assert.deepEqual(presentIn(lib, "a DOLLY IN shot").map((s) => s.name), ["dolly"]);
});

test("a category is used when any of its triggers is in the text; disabled and trigger-less shortcuts are ignored", () => {
  const { used, missing } = analyze(lib, "rain");
  assert.deepEqual(used.map((g) => g.cat), ["weather"]);
  assert.deepEqual(missing.map((g) => g.cat), ["camera"]);
});

test("habits: partners of what is here, strongest first, one-offs ignored, nothing already used", () => {
  const edges = [["rain", "dolly", 3], ["rain", "fog", 1], ["fog", "dolly", 2]];
  const got = byHabit(lib, edges, new Set(["rain"]), new Set(["rain"]), { both: true });
  assert.deepEqual(got.map((g) => [g.sc.name, g.n, g.with.name]), [["dolly", 3, "rain"]]);
});

test("a trigger is matched as the expander matches it", () => {
  const lib = [{ name: "fox", triggers: ["fox"] }, { name: "gh", triggers: ["golden hour"] }];
  assert.deepEqual(presentIn(lib, "a fox-like fox's walk").map((s) => s.name), []);
  assert.deepEqual(presentIn(lib, "GOLDEN\n  hour").map((s) => s.name), ["gh"]);
  assert.deepEqual(presentIn(lib, "(fox)").map((s) => s.name), ["fox"]);
});

test("ratings set the odds: liked comes first more often, disliked less, beside what it was rated with, and nothing is left out", () => {
  let seed = 7; const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const two = [{ name: "rain" }, { name: "fog" }], stats = { scores: { fog: 3 }, rated_pairs: [["neon", "rain", 9], ["dusk", "fog", 0.01]] };
  const first = (context) => Array.from({ length: 4000 }, () => drawn(two, liking(stats, new Set(context)), random)).filter((l) => l[0].name === "fog").length / 4000;
  assert.ok(Math.abs(first([]) - 0.75) < 0.03, "3 to 1");
  assert.ok(Math.abs(first(["neon"]) - 0.25) < 0.03, "3 to 9 beside neon");
  assert.ok(first(["dusk"]) > 0 && first(["dusk"]) < 0.06, "disliked beside dusk, never banned");
  assert.equal(drawn(two, liking({ scores: { fog: 1e-12 } }, new Set()), () => 0).length, 2);
  assert.equal(liking(null, new Set())("rain"), 1, "no ratings, or none could be read");
  assert.equal(liking({ scores: {} }, new Set())("constructor"), 1);
});

test("a disliked habit is offered below one that was not", () => {
  const edges = [["rain", "dolly", 5], ["rain", "fog", 3]], weight = liking({ scores: { dolly: 0.25 } }, new Set());
  assert.deepEqual(byHabit(lib, edges, new Set(["rain"]), new Set(["rain"]), { weight }).map((g) => g.sc.name), ["fog", "dolly"]);
});
