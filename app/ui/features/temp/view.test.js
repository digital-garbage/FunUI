import test from "node:test";
import assert from "node:assert/strict";
import { named } from "./view.js";
import { nameOfItem } from "../training/state.js";

test("a result, also an upscaled one, is called by when it was made; a file with a name keeps it", () => {
  const code = "a0dc51fe29a36b833e0296e9112a2954", file = (filename) => named({ filename, mtime: 1766500000 });
  for (const name of [`${code}.mp4`, `${code}${code}_2x_lanczos.mp4`]) assert.match(file(name), /2025/);
  assert.equal(file("harbour_2x.mp4"), "harbour_2x.mp4");
  assert.equal(nameOfItem({ src: { filename: `${code}_2x_lanczos.mp4` }, caption: "a lamp" }), "a lamp");
});
