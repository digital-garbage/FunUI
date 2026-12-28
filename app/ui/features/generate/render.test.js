import test from "node:test";
import assert from "node:assert/strict";
import { renderFor } from "../../shell/takes.js";

test("highlighting follows the queued expansion across takes without rerolling", async () => {
  const { buildInputs } = await import("./inputs.js");
  const { highlightText } = await import("../rating/mark.js");
  const { pickTake } = await import("../../shell/takes.js");
  const root = { id: "a", text: "$sky" };
  const project = { scenes: [root], frame_rate: 24, num_frames_per_scene: 97 };
  const slots = [{ id: "prompt", roles: [{ at: "generation.prompt", input: "words" }] }];
  const { inputs, expandedText } = await buildInputs({ project, scene: root, slots,
    expand: async () => ({ text: "cloudless blue sky" }) });
  assert.equal(expandedText, inputs.prompt.words);
  const [first, second] = [["first", expandedText], ["second", "sunset sky"]].map(([promptId, said]) => renderFor({ media: { filename: `${promptId}.mp4` }, secs: 4, promptId, text: root.text, expandedText: said }));
  project.scene_renders = { a: first };
  project.scene_variants = { a: [first, second] };
  root.text = "New wording";
  const read = async () => (await highlightText({ root, render: project.scene_renders.a })).text;
  assert.equal(await read(), "cloudless blue sky");
  pickTake(project, root, 1);
  assert.equal(await read(), "sunset sky");
  pickTake(project, root, 0);
  assert.equal(await read(), "cloudless blue sky");
});

test("older takes label reconstructed wording and use the saved scene text", async () => {
  const { highlightText } = await import("../rating/mark.js");
  const scene = { root: { text: "Changed" }, render: { text: "$sky" } };
  const app = { project: { project: { anchor: "Wide", variables: { sky: "blue" }, postfix: "day" } },
    api: { expandPrompt: async (b) => ({ text: [b.anchor, b.text.replace("$sky", b.variables.sky), b.postfix].join(" ") }) } };
  const result = await highlightText(scene, app);
  assert.equal(result.text, "Wide blue day");
  assert.match(result.note, /Rebuilt/);
});
