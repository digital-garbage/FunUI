import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { setupDom, teardownDom } from "./_dom.js";
import { LADDER } from "../internals/zlayer.js";

const doc = (name) => readFileSync(new URL(`../../../../docs/${name}`, import.meta.url), "utf8");
test.before(async () => { setupDom(); await import("../composer.js"); });
test.after(() => teardownDom());

test("the kit reference names every element with its variants, every inner file and every catalogue page", async () => {
  const { groups, variants } = await import("../internals/register.js");
  const text = doc("ui-kit-reference.md"), missing = [];
  const rows = text.split("\n").filter((l) => l.startsWith("| `"));
  for (const group of groups()) {
    const row = rows.filter((l) => l.startsWith(`| \`${group}\` |`)).join(" ");
    for (const v of variants(group)) if (!row.includes(`\`${v}\``)) missing.push(`${group}.${v}`);
  }
  for (const dir of ["../internals/", "../../catalogue/"]) for (const f of readdirSync(new URL(dir, import.meta.url)))
    if ((dir.includes("internals") ? f.endsWith(".js") : f.endsWith(".html")) && !text.includes(`\`${f}\``)) missing.push(f);
  assert.deepEqual(missing, []);
});

test("the kit reference names the file each group is defined in", () => {
  const table = doc("ui-kit-reference.md").split("### Where each group lives")[1].split("\n## ")[0], wrong = [];
  for (const line of table.split("\n").filter((l) => /^\| `\w+\.js`/.test(l))) {
    const [files, groups] = line.split("|").slice(1, 3), text = [...files.matchAll(/`(\w+\.js)`/g)].map(([, f]) => readFileSync(new URL(`../elements/${f}`, import.meta.url), "utf8")).join("\n");
    for (const [, g] of groups.replace(/\([^)]*\)/g, "").matchAll(/`(\w+)`/g)) if (!text.includes(`define("${g}"`)) wrong.push(`${g} is not in ${files.trim()}`);
  }
  assert.deepEqual(wrong, []);
});

test("the design guide gives the layers in the order the kit uses", () => {
  const line = doc("ui-design-guidelines.md").split("\n").find((l) => l.startsWith("Order, low to high:"));
  assert.deepEqual([...line.split(". ")[0].matchAll(/`(\w+)`/g)].map((m) => m[1]), LADDER);
});
