import test from "node:test";
import assert from "node:assert/strict";
import { mood } from "./mood.js";
import { free, take } from "./renders.js";
import { ratedIn } from "../features/settings/taste.js";

test("a forgotten rating is none: no mark, not counted", () => {
  assert.deepEqual(["10", "1", "-Just forget it-", "", "Disliked: Blurry details"].map(mood), ["liked", "disliked", "", "", "disliked"]);
  assert.equal(ratedIn({ scenes: [{ rating: "-Just forget it-" }, { rating: "10" }] }).labelled, 1);
});

test("one step at a time works on a video", () => {
  const m = { filename: "a.mp4" };
  assert.equal(take(m), true);
  assert.equal(take({ ...m }), false);
  free(m);
  assert.equal(take(m), true);
  free(m);
});
