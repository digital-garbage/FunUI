import test from "node:test";
import assert from "node:assert/strict";
import { FORGET, nameOf, tasteOf } from "./choices.js";

test("a saved rating reads as words; no rating or a forgotten one reads as nothing", () => {
  assert.equal(nameOf("10"), "Liked");
  assert.equal(nameOf("Disliked: bad image"), "Disliked - bad image");
  assert.equal(nameOf("7|loved"), "7/10");
  assert.equal(nameOf(""), "");
  assert.equal(nameOf(FORGET), "");
});

test("what a rating teaches: liked or disliked, which way a dislike went, forget clears, unknown words teach nothing", () => {
  assert.deepEqual(tasteOf("10"), { rating: "liked", axis: null });
  assert.deepEqual(tasteOf("1"), { rating: "disliked", axis: null });
  assert.deepEqual(tasteOf("Disliked: bad composition"), { rating: "disliked", axis: "composition" });
  assert.equal(tasteOf(FORGET), "clear");
  assert.equal(tasteOf(""), "clear");
  assert.equal(tasteOf("Perfect"), null);
});

test("all aspect reasons and mixed verdicts round-trip without losing the other positives", async () => {
  const { ASPECTS, detailedRating, faultsOf } = await import("./choices.js");
  assert.equal(detailedRating({}), "10");
  for (const [axis, spec] of Object.entries(ASPECTS)) {
    for (const code of Object.keys(spec.issues)) {
      const faults = { [axis]: code };
      const stored = detailedRating(faults);
      assert.deepEqual(faultsOf(stored), faults);
      assert.deepEqual(tasteOf(stored), { rating: "disliked", axis: null, faults });
      assert.equal(nameOf(stored), spec.issues[code]);
    }
  }
  const mixed = { motion: "little", quality: "blurry", variability: "inconsistent" };
  assert.deepEqual(tasteOf(detailedRating(mixed)).faults, mixed);
});

test("region selection accounts for letterboxing", async () => {
  const { cellAt } = await import("../../composer/elements/gallery.js");
  const video = { videoWidth: 200, videoHeight: 100,
    getBoundingClientRect: () => ({ width: 200, height: 200, top: 10, left: 10 }) };
  assert.equal(cellAt(video, 30, 25), null);
  assert.equal(cellAt(video, 30, 65), 0);
  assert.equal(cellAt(video, 190, 155), 15);
});
