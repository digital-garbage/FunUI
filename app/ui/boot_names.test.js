import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

test("boot never replaces app.maintenance, which the Updates tab, Welcome and the CUDA warning call", () => {
  const boot = readFileSync(new URL("./boot.js", import.meta.url), "utf8");
  assert.match(boot, /maintenance: createMaintenance\(/);
  assert.doesNotMatch(boot, /app\.maintenance\s*=[^=]/);
});
