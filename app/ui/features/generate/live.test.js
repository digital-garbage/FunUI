import test from "node:test";
import assert from "node:assert/strict";
import { resumeAt } from "./live.js";

test("a swapped-in longer file resumes where the old one was, playing or not", () => {
  assert.deepEqual(resumeAt({ currentTime: 3.5, paused: false, ended: false }), { time: 3.5, playing: true });
  assert.deepEqual(resumeAt({ currentTime: 3.5, paused: true, ended: false }), { time: 3.5, playing: false });
  assert.deepEqual(resumeAt({ currentTime: 9, paused: false, ended: true }), { time: 9, playing: false });
  assert.deepEqual(resumeAt(null), { time: 0, playing: false });
});
