import test from "node:test";
import assert from "node:assert/strict";

test("dropEnd cuts code points, not UTF-16 units", async () => {
  const { dropEnd } = await import("./chatkit.js");
  assert.equal(dropEnd("a\u{1F600}b", 2), "a");
  assert.equal(dropEnd("abc", 0), "abc");
});
