import test from "node:test";
import assert from "node:assert/strict";
import { buildInputs } from "./inputs.js";
import { kinds } from "../../shell/bin.js";

const slots = [
  { id: "p", roles: [{ at: "generation.prompt", input: "text" }] },
  { id: "s", roles: [{ at: "assets.source_image" }] },
  { id: "k", roles: [{ at: "project.video", input: "steps" }, { at: "project.negative", input: "neg" }] },
];

test("each value lands on the slot whose role asks for it", async () => {
  const { inputs } = await buildInputs({ project: { video: { steps: 8 }, negative: "blur" }, scene: { text: "a cat", source_image: "m1" }, slots,
    expand: async ({ text }) => ({ text: `[${text}]` }) });
  assert.deepEqual(inputs, { p: { text: "[a cat]" }, s: { media_id: "m1" }, k: { steps: 8, neg: "blur" } });
});

test("a failing expander sends the typed text", async () => {
  const { inputs } = await buildInputs({ project: {}, scene: { text: "x" }, slots, expand: async () => { throw new Error("down"); } });
  assert.equal(inputs.p.text, "x");
});

test("a failing expander is said, not silent", async () => {
  const r = await buildInputs({ project: {}, scene: { text: "x" }, slots, expand: async () => null });
  assert.ok(r.notes.some((n) => /could not be expanded/.test(n)));
  const ok = await buildInputs({ project: {}, scene: { text: "x" }, slots, expand: async () => ({ text: "x" }) });
  assert.ok(!ok.notes.some((n) => /could not be expanded/.test(n)));
});

test("a role that drives length is fed from the project number the timeline draws", async () => {
  const s = [{ id: "k", roles: [{ at: "project.video", input: "length", drives: "frames" }, { at: "project.video", input: "width" }] }];
  const { inputs } = await buildInputs({ project: { num_frames_per_scene: 49, video: { length: 97, width: 640 } }, scene: {}, slots: s, expand: async () => null });
  assert.deepEqual(inputs.k, { length: 49, width: 640 });
});

test("no prompt role is reported, not silently ignored", async () => {
  const { noPrompt } = await buildInputs({ project: {}, scene: { text: "x" }, slots: [], expand: async () => null });
  assert.equal(noPrompt, true);
});

test("each build draws a fresh seed, and a unit's own length overrides the project's", async () => {
  const s = [{ id: "n", roles: [{ at: "generation.seed", input: "seed" }, { at: "project.video", input: "length", drives: "frames" }] }];
  const args = { project: { num_frames_per_scene: 97 }, scene: {}, slots: s, expand: async () => null, frames: 49 };
  const a = await buildInputs({ ...args, seed: () => 1 }), b = await buildInputs({ ...args, seed: () => 2 });
  assert.deepEqual([a.inputs.n.seed, b.inputs.n.seed, a.inputs.n.length], [1, 2, 49]);
});

test("a scene with a picture starts from it, one without starts from the prompt alone", async () => {
  const run = (scene) => buildInputs({ project: {}, scene: { text: "a cat", ...scene }, slots, expand: async ({ text }) => ({ text }) });
  assert.equal((await run({ source_image: "m1" })).inputs.s.media_id, "m1");
  assert.equal((await run({})).inputs.s.media_id, "");
});

test("a hook's inputs are merged and its notes come back", async () => {
  const hook = ({ scene }) => ({ inputs: { k: { extra: scene.text } }, notes: ["said"] });
  const r = await buildInputs({ project: {}, scene: { text: "x" }, slots, hooks: [hook, () => null], expand: async ({ text }) => ({ text }) });
  assert.equal(r.inputs.k.extra, "x");
  assert.deepEqual(r.notes, ["said"]);
});

test("a hook that throws does not stop the run: its problem comes back as a note", async () => {
  const r = await buildInputs({ project: {}, scene: { text: "x" }, slots, hooks: [() => { throw new Error("boom"); }], expand: async ({ text }) => ({ text }) });
  assert.equal(r.inputs.p.text, "x");
  assert.match(r.notes[0], /boom/);
});

test("a shot with no text and no first frame is said; text from the project's anchor counts as text", async () => {
  const expand = async ({ text, anchor }) => ({ text: [anchor, text].filter(Boolean).join(" ") });
  const said = async (project, scene) => (await buildInputs({ project, scene, slots, expand })).notes.some((n) => /no text/.test(n));
  assert.equal(await said({}, { text: "  " }), true);
  assert.equal(await said({ anchor: "a cat" }, { text: "" }), false);
  const frames = [...slots, { id: "f", roles: [{ at: "assets.first_frame", input: "media_id" }] }, { id: "l", roles: [{ at: "assets.last_frame", input: "media_id" }] }];
  const with_ = async (scene) => (await buildInputs({ project: {}, scene: { text: "", ...scene }, slots: frames, expand })).notes.some((n) => /no text/.test(n));
  assert.equal(await with_({ first_frame: "m1" }), false);
  assert.equal(await with_({ last_frame: "m1" }), false);
  assert.equal(await with_({ source_image: "m1" }), true, "an aspect ratio source only gives the shape");
});

test("the no-text note goes by what is sent: a carried frame counts, a scene with nothing does not", async () => {
  const expand = async ({ text }) => ({ text });
  const slots = [{ id: "p", roles: [{ at: "generation.prompt", input: "text" }] }, { id: "m", roles: [{ at: "assets.motion_context", input: "motion_context" }] }];
  const carry = [async () => ({ inputs: { m: { motion_context: "frame" } } })];
  const noted = async (project, scene, hooks = []) => (await buildInputs({ project, scene, slots, expand, hooks })).notes.some((n) => /no text/.test(n));
  assert.equal(await noted({}, { text: "" }, carry), false);
  assert.equal(await noted({}, { text: "" }), true);
});

test("a fixed seed (seed: null) sends no seed: the seed node's own number runs", async () => {
  const s = [{ id: "n", roles: [{ at: "generation.seed", input: "seed" }], inputs: { seed: 7 } }];
  const { inputs } = await buildInputs({ project: {}, scene: {}, slots: s, expand: async () => null, seed: null });
  assert.equal((inputs.n || {}).seed, undefined);
});

test("the shot camera is told which project this is, whatever roles the saved pipeline carries", async () => {
  const slots = [{ id: "shot_camera", module: "shot_camera", roles: [] }];
  const { inputs } = await buildInputs({ project: { id: "proj1", scenes: [], video: {} }, scene: { id: "s", text: "x", references: [] }, slots, expand: async ({ text }) => ({ text }) });
  assert.equal(inputs.shot_camera.project, "proj1");
});

test("the prompt enhancer's picture switch is the person's: a run never turns it off, whatever pictures the scene has", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "f", name: "f.png", kind: "image" }, { id: "p1", name: "p1.png", kind: "image" }]);
  const s = [{ id: "first", roles: [{ at: "assets.first_frame", input: "media_id" }] }, { id: "e", node: "FunUIEnhancePrompt", inputs: { use_image: true } },
    { id: "ref1", roles: [{ at: "assets.reference_1", input: "media_id" }] }];
  for (const scene of [{}, { first_frame: "f" }, { references: ["p1"] }]) assert.equal((await buildInputs({ project: {}, scene, slots: s, expand: async () => null })).inputs.e, undefined);
  learn([]);
});

test("a reference video is prepared as the project says, and untouched when it is off", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "vid", name: "v.mp4", kind: "video" }]);
  const s = [{ id: "ref1", node: "Loader", roles: [{ at: "assets.reference_1", input: "media_id" }] }, { id: "r2v", node: "Model", inputs: {} }];
  const run = async (project, scene) => (await buildInputs({ project: { video: {}, frame_rate: 24, ...project }, scene: { text: "x", references: ["vid"], ...scene }, slots: s, expand: async () => null })).inputs.ref1;
  assert.equal((await run({}, {})).prepare, undefined);
  const on = { video_input: { on: true, skip_first: 5, every_nth: 2 } };
  const got = JSON.parse((await run(on, {})).prepare);
  assert.equal(got.skip_first, 5);
  assert.equal(got.every_nth, 2);
  assert.equal(got.fps, 24);          // "the project's FPS"
  assert.equal(JSON.parse((await run({ video_input: { on: true, fps_from: "source" } }, {})).prepare).fps, 0);
  assert.equal((await run({}, { video_input: { on: true, skip_first: 9 } })).prepare, undefined);          // a scene's old own settings are not read
  learn([]);
});

test("the project's start picture fit reaches the fit slot", async () => {
  const s = [{ id: "f", node: "FunUIFitPicture", roles: [{ at: "project.picture_fit", input: "fit" }], inputs: { fit: "crop" } }];
  const run = (project) => buildInputs({ project, scene: {}, slots: s, expand: async () => null });
  assert.deepEqual((await run({ picture_fit: "pad", video: {} })).inputs.f, { fit: "pad" });
});

test("the project's Short side / Long side choice reaches the aspect slot", async () => {
  const s = [{ id: "a", node: "FunUIAspectSize", roles: [{ at: "project.video", input: "width" }, { at: "project.video", input: "height" }, { at: "project.resolution_basis", input: "basis" }], inputs: { width: 1344, height: 768, basis: "short" } }];
  const run = (project) => buildInputs({ project, scene: {}, slots: s, expand: async () => null });
  assert.deepEqual((await run({ resolution_basis: "long", video: { width: 1024, height: 1024 } })).inputs.a, { width: 1024, height: 1024, basis: "long" });
});

test("a hook's carried frame takes the next free reference slot, after the scene's own, and is said when no slot is left", async () => {
  const refs = [{ id: "m", node: "Model" }, ...[1, 2].map((n) => ({ id: `r${n}`, node: "Loader", roles: [{ at: `assets.reference_${n}`, input: "media_id" }] }))];
  const carry = [async () => ({ references: ["frame"], notes: [] })];
  const run = (scene, extra = {}) => buildInputs({ project: {}, scene, slots: refs, expand: async ({ text }) => ({ text }), hooks: carry, ...extra });
  const one = await run({ text: "", references: ["mine"] });
  assert.deepEqual([one.inputs.r1.media_id, one.inputs.r2.media_id, one.unwired], ["mine", "frame", 0]);
  assert.deepEqual(one.placed, [{ media_id: "frame", reference: 2 }]);
  const full = await run({ text: "", references: ["a", "b"] });
  assert.deepEqual([full.inputs.r1.media_id, full.inputs.r2.media_id, full.unwired], ["a", "b", 1]);
  assert.deepEqual(full.placed, []);
  assert.equal(kinds.get("frame"), "image");
});

test("a picture on the scene (the aspect source) never changes what the references do", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "pic", name: "p.png", kind: "image" }, { id: "vid", name: "v.mp4", kind: "video" }]);
  const wired = (n) => ({ id: `r${n}`, node: "Loader", roles: [{ at: `assets.reference_${n}`, input: "media_id" }] });
  const sets = {
    h3: [{ id: "m", node: "Model" }, { id: "src", node: "FunUILoadMedia", roles: [{ at: "assets.source_image", input: "media_id" }] }, wired(1), wired(2)],
    sd: [{ id: "src", node: "FunUILoadMedia", roles: [{ at: "assets.source_image", input: "media_id" }] }],
  };
  const carry = [async () => ({ references: ["frame"] })];
  for (const [name, slots] of Object.entries(sets)) {
    const run = (scene) => buildInputs({ project: { video: {} }, scene: { text: "x", references: ["vid"], ...scene }, slots, expand: async () => null, hooks: carry });
    const [without, withPic] = [await run({}), await run({ source_image: "pic" })];
    const refs = (r) => Object.fromEntries(Object.entries(r.inputs).filter(([id]) => id !== "src"));
    assert.deepEqual([refs(withPic), withPic.unwired, withPic.placed], [refs(without), without.unwired, without.placed], name);
  }
  learn([]);
});

test("a carried picture goes after a pinned reference instead of into the free number below it", async () => {
  const refs = [{ id: "m", node: "Model" }, ...[1, 2, 3].map((n) => ({ id: `r${n}`, node: "Loader", roles: [{ at: `assets.reference_${n}`, input: "media_id" }] }))];
  const carry = [async () => ({ references: ["frame"], notes: [] })];
  const r = await buildInputs({ project: { fixed_references: { pinned: 2 } }, scene: { text: "", references: [] }, slots: refs, expand: async ({ text }) => ({ text }), hooks: carry });
  assert.equal(r.inputs.r2.media_id, "pinned", "the pinned picture keeps number 2");
  assert.equal(r.inputs.r3.media_id, "frame");
  assert.equal(r.inputs.r1, undefined);
});

test("a carried picture takes the last number, several carried pictures take the next ones, and the one past the end is said in words", async () => {
  const refs = [{ id: "m", node: "Model" }, ...Array.from({ length: 16 }, (_, k) => ({ id: `r${k + 1}`, node: "Loader", roles: [{ at: `assets.reference_${k + 1}`, input: "media_id" }] }))];
  const carry = [async () => ({ references: ["f1", "f2"], notes: [] }), async () => ({ references: ["f3"], notes: [] })];
  const r = await buildInputs({ project: { fixed_references: { q: 14 } }, scene: { text: "", references: [] }, slots: refs, expand: async ({ text }) => ({ text }), hooks: carry });
  assert.deepEqual([r.inputs.r14.media_id, r.inputs.r15.media_id, r.inputs.r16.media_id], ["q", "f1", "f2"], "numbers 15 and 16 go to the first two carried pictures");
  assert.equal(r.unwired, 1);
  assert.match(r.left.find((l) => l.id === "f3").why, /no reference number is left/);
});

test("a carried picture with no reference number left is counted and said, and moves no other reference", async () => {
  const refs = [{ id: "m", node: "Model" }, ...Array.from({ length: 16 }, (_, k) => ({ id: `r${k + 1}`, node: "Loader", roles: [{ at: `assets.reference_${k + 1}`, input: "media_id" }] }))];
  const carry = [async () => ({ references: ["frame"], notes: [] })];
  const r = await buildInputs({ project: { fixed_references: { q: 10, p: 16 } }, scene: { text: "", references: [] }, slots: refs, expand: async ({ text }) => ({ text }), hooks: carry });
  assert.equal(r.inputs.r10.media_id, "q", "q keeps its number");
  assert.equal(r.inputs.r16.media_id, "p");
  assert.equal(Object.values(r.inputs).filter((v) => v.media_id === "frame").length, 0, "the frame is placed nowhere");
  assert.equal(r.unwired, 1);
  assert.equal(r.left.find((l) => l.id === "frame").what, "a carried picture");
});

test("the enhancer in own-text mode is told where the global prefix and postfix sit; in whole mode nothing extra is asked or sent", async () => {
  const mk = (scope) => [{ id: "p", node: "Prompt", roles: [{ at: "generation.prompt", input: "text" }] }, { id: "e", node: "FunUIEnhancePrompt", inputs: { scope } }];
  const asked = [];
  const expand = async (b) => { asked.push(b); return { text: "Pre. a fox. Post.", parts: b.parts ? { head: "Pre.", tail: "Post." } : undefined }; };
  const own = await buildInputs({ project: { anchor: "Pre.", postfix: "Post.", postfix_enabled: true }, scene: { text: "a fox." }, slots: mk("own"), expand });
  assert.equal(asked[0].parts, true);
  assert.deepEqual(own.inputs.e, { head: "Pre.", tail: "Post." });
  assert.equal(own.inputs.p.text, "Pre. a fox. Post.");
  const whole = await buildInputs({ project: {}, scene: { text: "a fox." }, slots: mk("whole"), expand });
  assert.equal(asked[1].parts, undefined);
  assert.equal(whole.inputs.e, undefined);
  const lost = await buildInputs({ project: {}, scene: { text: "a fox." }, slots: mk("own"), expand: async () => ({ text: "x", parts: null }) });
  assert.deepEqual(lost.inputs.e, { enabled: false });
  assert.ok(lost.notes.some((n) => /enhancer was skipped/.test(n)));
});

test("own-text mode in a multi-scene run: each scene's run gets its own prefix and postfix, nothing carries over", async () => {
  const s = [{ id: "p", node: "Prompt", roles: [{ at: "generation.prompt", input: "text" }] }, { id: "e", node: "FunUIEnhancePrompt", inputs: { scope: "own" } }];
  const project = { anchor: "Grain.", postfix: "No text.", postfix_enabled: true };
  const expand = async (b) => { const feature = b.anchor.split(" ").pop(); return { text: `${b.anchor} ${b.text} ${b.postfix}`, parts: { head: b.anchor, tail: `${b.postfix}` }, feature }; };
  const runs = [];
  for (const [text, prefix] of [["scene one", ["Cam A."]], ["scene two", ["Cam B."]], ["scene three", []]]) runs.push(await buildInputs({ project, scene: { text }, slots: s, expand, prefix }));
  assert.deepEqual(runs.map((r) => r.inputs.e.head), ["Cam A. Grain.", "Cam B. Grain.", "Grain."]);
  assert.deepEqual(runs.map((r) => r.inputs.p.text), ["Cam A. Grain. scene one No text.", "Cam B. Grain. scene two No text.", "Grain. scene three No text."]);
  assert.ok(runs.every((r) => r.inputs.e.tail === "No text."));
});

test("the enhancer is told which reference is the previous scene's carried last frame, and a switch with nothing carried is said", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "binpic", name: "b.png", kind: "image" }]);
  const wired = (n) => ({ id: `slot${n}`, node: "Loader", roles: [{ at: `assets.reference_${n}`, input: "media_id" }] });
  const slots = (last_frame) => [wired(1), wired(2), { id: "e", node: "FunUIEnhancePrompt", inputs: { use_image: true, last_frame } }];
  const run = (last_frame, carried) => buildInputs({ project: {}, scene: { text: "x", references: ["binpic"] }, slots: slots(last_frame), expand: async ({ text }) => ({ text }), hooks: carried ? [async () => ({ references: ["frame9"] })] : [] });
  const said = (r) => r.notes.some((n) => /last frame.*own pictures/.test(n));
  for (const on of [true, false]) {
    const r = await run(on, true);
    assert.deepEqual([r.inputs.e, r.inputs.slot2.media_id, said(r)], [{ carried_picture: "reference_2" }, "frame9", false]);
  }
  assert.deepEqual([(await run(false, false)).inputs.e, said(await run(false, false)), said(await run(true, false))], [undefined, false, true]);
  learn([]);
});

test("Pass the rating names the scene's own rating when run again, else the scene right before when it was rated, and only when switched on", async () => {
  const scenes = [{ id: "a", text: "a", rating: "liked" }, { id: "b", text: "b" }, { id: "c", text: "c" }];
  const go = (on, scene) => buildInputs({ project: { scenes }, scene, slots: [{ id: "e", node: "FunUIEnhancePrompt", inputs: { pass_rating: on, to_chat: true } }], expand: async ({ text }) => ({ text }) });
  assert.equal((await go(true, scenes[2])).inputs.e.rating_line, "");          // the one before is unrated: an older scene's rating is not put after its answer
  assert.match((await go(true, scenes[0])).inputs.e.rating_line, /liked/);          // run again: its own rating, the answer it is about to correct
  assert.match((await go(true, scenes[1])).inputs.e.rating_line, /liked/);          // an unrated scene right after a rated one
  assert.equal((await go(true, scenes[1])).inputs.e.rating_scene, "a");          // the line says which scene it is about
  assert.equal((await go(false, scenes[2])).inputs.e.rating_line, undefined);
});

test("Send everything into chat names the project's conversation, and Reset starts a new one", async () => {
  const go = (on, epoch) => buildInputs({ project: { id: "p1", scenes: [], editor_settings: { enhance_chat_epoch: epoch } }, scene: { id: "s", text: "x" }, slots: [{ id: "e", node: "FunUIEnhancePrompt", inputs: { to_chat: on } }], expand: async ({ text }) => ({ text }) });
  assert.equal((await go(true, 2)).inputs.e.conversation, "p1:2");
  assert.equal((await go(true, undefined)).inputs.e.conversation, "p1:0");
  assert.equal((await go(false, 2)).inputs.e?.conversation, undefined);
  assert.equal((await go(true, 2)).inputs.e.scene, "s");          // a label onlyn
  assert.equal((await go(false, 2)).inputs.e?.scene, undefined);
});

test("the rating line takes a custom opening", async () => {
  const scenes = [{ id: "a", text: "a", rating: "10" }, { id: "b", text: "b" }];
  const mine = await buildInputs({ project: { scenes }, scene: scenes[1], slots: [{ id: "e", node: "FunUIEnhancePrompt", inputs: { pass_rating: true, to_chat: true, rating_prefix: "Viewer verdict:" } }], expand: async ({ text }) => ({ text }) });
  assert.equal(mine.inputs.e.rating_line, "Viewer verdict: Liked");
});

test("Pass the rating sends nothing while Send everything into chat is off", async () => {
  const scenes = [{ id: "a", text: "a", rating: "10" }, { id: "b", text: "b" }];
  const r = await buildInputs({ project: { scenes, editor_settings: { rating_comment: "slow" } }, scene: scenes[1], slots: [{ id: "e", node: "FunUIEnhancePrompt", inputs: { pass_rating: true, to_chat: false } }], expand: async ({ text }) => ({ text }) });
  assert.equal(r.inputs.e?.rating_line, undefined);
});

test("a first and a last frame go to their own slots, apart from the aspect source", async () => {
  const withFrames = [...slots, { id: "ff", roles: [{ at: "assets.first_frame", input: "media_id" }] }, { id: "lf", roles: [{ at: "assets.last_frame", input: "media_id" }] }];
  const { inputs } = await buildInputs({ project: {}, scene: { text: "a cat", source_image: "shape", first_frame: "m1", last_frame: "m2" }, slots: withFrames, expand: async ({ text }) => ({ text }) });
  assert.equal(inputs.ff.media_id, "m1");
  assert.equal(inputs.lf.media_id, "m2");
  assert.equal(inputs.s.media_id, "shape");
  const none = await buildInputs({ project: {}, scene: { text: "a cat" }, slots: withFrames, expand: async ({ text }) => ({ text }) });
  assert.equal(none.inputs.ff.media_id, "");
});

test("Streaming's timed prompts get what the scene's prompt gets, line by line, with their times kept", async () => {
  const withStream = [...slots, { id: "st", module: "streaming", inputs: { timed: "5: a dog runs\n1:30: it sleeps\n\nnot a timed line" }, roles: [] }];
  const { inputs } = await buildInputs({ project: { postfix: "film" }, scene: { text: "a cat" }, slots: withStream,
    expand: async ({ text, postfix }) => ({ text: `<${text}> ${postfix}` }) });
  assert.equal(inputs.st.timed, "5: <a dog runs> film\n1:30: <it sleeps> film\n\nnot a timed line");
  const inTree = [...slots, { id: "settings", node: "FunUI Settings", inputs: { settings: JSON.stringify({ streaming: { timed: "5: a dog runs", every: 2 }, lora: { x: 1 } }) }, roles: [] }];
  const treed = await buildInputs({ project: { postfix: "film" }, scene: { text: "a cat" }, slots: inTree, expand: async ({ text, postfix }) => ({ text: `<${text}> ${postfix}` }) });
  assert.deepEqual(JSON.parse(treed.inputs.settings.settings), { streaming: { timed: "5: <a dog runs> film", every: 2 }, lora: { x: 1 } });
  const down = await buildInputs({ project: {}, scene: { text: "x" }, slots: withStream, expand: async () => { throw new Error("down"); } });
  assert.equal(down.inputs.st.timed, "5: a dog runs\n1:30: it sleeps\n\nnot a timed line");
});

test("timed lines in a scene's own text leave the prompt and join Streaming's timed prompts", async () => {
  const id = async ({ text }) => ({ text });
  const tree = (on) => [...slots, { id: "settings", node: "FunUI Settings", inputs: { settings: JSON.stringify({ streaming: { enabled: on, timed: "2: rain" } }) }, roles: [] }];
  const scene = { text: "a cat on a roof\n&10: the cat jumps\n& 1:05: it lands in snow\n12: stays in the prompt" };
  const on = await buildInputs({ project: {}, scene, slots: tree(true), expand: id });
  assert.equal(on.inputs.p.text, "a cat on a roof\n12: stays in the prompt");
  assert.equal(JSON.parse(on.inputs.settings.settings).streaming.timed, "2: rain\n10: the cat jumps\n1:05: it lands in snow");
  const card = await buildInputs({ project: {}, scene, slots: [...slots, { id: "st", module: "streaming", inputs: { enabled: true }, roles: [] }], expand: id });
  assert.equal(card.inputs.st.timed, "10: the cat jumps\n1:05: it lands in snow");
  const off = await buildInputs({ project: {}, scene, slots: tree(false), expand: id });
  assert.equal(off.inputs.p.text, "a cat on a roof\n12: stays in the prompt");
  assert.equal(JSON.parse(off.inputs.settings.settings).streaming.timed, "2: rain");
  assert.ok(off.notes.some((n) => n.includes("timed lines")));
  const plain = await buildInputs({ project: {}, scene: { text: "a cat\n16:9 framing" }, slots, expand: id });
  assert.equal(plain.inputs.p.text, "a cat\n16:9 framing");
});

test("the finished words of an earlier run go out as they were, and nothing is expanded again", async () => {
  let asked = 0;
  const r = await buildInputs({ project: { anchor: "changed since" }, scene: { text: "$x" }, slots, words: "a red fox", expand: async () => { asked += 1; return { text: "a blue fox" }; } });
  assert.deepEqual([r.inputs.p.text, r.expandedText, asked], ["a red fox", "a red fox", 0]);
});
