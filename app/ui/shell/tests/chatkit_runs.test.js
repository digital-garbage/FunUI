import test from "node:test";
import assert from "node:assert/strict";
import { ownRuns } from "../chatkit.js";

test("a project is shown its own rewrites, not another project's", () => {
  const runs = [{ n: 1 }, { n: 2, project: "p1" }, { n: 3, project: "p2" }, { n: 4, conversation: "p2:0" }, { n: 5, conversation: "p1:3" }];
  assert.deepEqual(ownRuns(runs, { id: "p1" }).map((r) => r.n), [1, 2, 5]);
});
