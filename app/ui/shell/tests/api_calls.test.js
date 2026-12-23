// Every server call the interface makes is one that shell/api.js has: tests hand in stand-ins, so a removed one would only fail in the browser.
import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { api } from "../api.js";

const UI = fileURLToPath(new URL("../../", import.meta.url));
// elements: the kit names its own handles "api" too.
const files = (dir) => readdirSync(dir).flatMap((name) => { const at = join(dir, name); return statSync(at).isDirectory() ? (name === "tests" || name === "elements" ? [] : files(at)) : /\.js$/.test(name) && !/\.test\.js$/.test(name) ? [at] : []; });

test("every call on the api exists", () => {
  const seen = new Set(), missing = [];
  for (const file of files(UI)) {
    for (const [, name] of readFileSync(file, "utf8").matchAll(/(?:\bapp\.|[^.\w])(?:api|API|rawApi)\??\.([A-Za-z]\w*)/g)) {
      seen.add(name);
      if (name !== "js" && !(name in api)) missing.push(`${file.slice(UI.length)}: ${name}`);
    }
  }
  assert.ok(seen.size > 100, `only ${seen.size} calls were found`);
  assert.deepEqual(missing, []);
});
