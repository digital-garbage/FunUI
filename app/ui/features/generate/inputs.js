// What one run sends: the scene's prompt (expanded with anchor/postfix/$variables), the project's video
// settings, the scene's picked media -- each placed by the ROLE a pipeline slot declares, never by slot id.
import { MAX_REFERENCES, referenceNumbers, sceneReferences, wireReferences } from "../../shell/reference_wiring.js";
import { kinds } from "../../shell/bin.js";
import { NOT_RATED, RATING_PREFIX, nameOf } from "../rating/choices.js";
import { anchorOf, DRIVEN, MAX_GUIDES, orderedScenes } from "../../shell/scenes.js";
import { activeVideoInput, videoInputJson } from "../../shell/video_input.js";

const TIMED_LINE = /^\s*&\s*((?:\d+:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*s?)\s*:\s*\S.*)$/;      // "&" marks it: no prompt line is ever taken for a time

/** Whether a lone "sh" in a prompt becomes the next "[Shot N]" (a project switch, kept with the project). */
/** What the finished prompt of a scene is made from, as the server's expansion takes it: the subject texts of its references (`before`), its prefix, `text`, the postfix, $variables. */
export const craft = (scene, project, text, before = []) => ({ text, anchor: [...before, anchorOf(scene, project)].filter((x) => x && String(x).trim()).join(" "), postfix: project.postfix,
  postfix_enabled: project.postfix_enabled, variables: project.variables, shot_numbers: shotNumbers(project) });
/** The texts features put before a scene's prompt. One that fails is left out. */
export const textsBefore = (app, scene, project) => (app.promptPrefix || []).flatMap((f) => { try { return f(scene, project); } catch { return []; } });
export const shotNumbers = (project) => ((project && project.editor_settings) || {}).shot_numbers === true;

/** A scene's text split into the prompt itself and its timed lines ("&10: ..." or "&1:30: ..."), each without its "&". */
export function splitTimed(text) {
  const keep = [], timed = [];
  for (const line of String(text || "").split("\n")) {
    const m = TIMED_LINE.exec(line);
    if (m) timed.push(m[1]); else keep.push(line);
  }
  return { text: timed.length ? keep.join("\n").trim() : String(text || ""), timed };
}

export const rolesAt = (slots, at) => (slots || []).flatMap((s) => (s.roles || []).filter((r) => r.at === at).map((role) => ({ slot: s, role })));

/** `frames`: how long this unit is (its clips together); a fresh `seed` per call so a re-roll is a different result (`seed: null` keeps the node's own);
 *  `words`: the finished prompt of an earlier run, sent again as it was instead of expanding the text (a shortcut would draw other words). */
export async function buildInputs({ project, scene, slots, expand, frames, words, hooks = [], prefix = [], seed = () => Math.floor(Math.random() * 2 ** 31) }) {
  const raw = {};
  const put = (slot, name, value) => { raw[slot.id] = { ...raw[slot.id], [name]: value }; };

  for (const { slot, role } of (slots || []).flatMap((s) => (s.roles || []).filter((r) => (r.at || "").startsWith("project.") && r.input).map((role) => ({ slot: s, role })))) {
    const video = project.video || {};
    const v = role.at === "project.negative" ? project.negative : role.at === "project.resolution_basis" ? project.resolution_basis
      : DRIVEN[role.drives] ? (role.drives === "frames" && frames ? frames : project[DRIVEN[role.drives]]) : video[role.input];
    if (v !== undefined && v !== null && v !== "") put(slot, role.input, v);
  }
  if (seed) for (const { slot, role } of rolesAt(slots, "generation.seed")) put(slot, role.input, seed());      // null: the seed node's own number runs
  for (const slot of (slots || []).filter((s) => s.module === "shot_camera")) put(slot, "project", project.id || "");      // what the shot camera keeps per project (the words focus infusion draws on), also for pipelines saved before it was asked for
  const source = rolesAt(slots, "assets.source_image")[0];
  const plan = sceneReferences(scene, project.fixed_references);
  // Hooks run first: one may add pictures to this run's references (a carried frame takes the next free slot), which the
  // start and the wiring below must see. What else they return (inputs, notes) is merged further down, where it always was.
  const outs = [], hookNotes = [], carried = [];
  for (const hook of hooks) {
    let out;
    try { out = (await hook({ project, scene, slots, frames })) || {}; } catch (err) { hookNotes.push(`An add-on's input could not be added to this run: ${err.message}`); continue; }
    outs.push(out);
    for (const id of out.references || []) if (id && !plan.ids.includes(id)) { plan.ids = [...plan.ids, id]; if (!kinds.has(id)) kinds.set(id, "image"); carried.push(id); }
  }
  // A carried picture goes after everything the scene and the project hold, not into a gap below a pinned reference (that would move the pinned one's model input off its number).
  // With no number left it is not placed at all: it is counted and said.
  const noRoom = [];
  if (carried.length) {
    const own = plan.ids.filter((id) => !carried.includes(id)), nums = referenceNumbers(own, plan.pins);
    let top = Math.max(0, ...nums);
    const pins = { ...plan.pins };
    for (const id of carried) { if (top < MAX_REFERENCES) pins[id] = ++top; else noRoom.push(id); }
    plan.pins = pins;
    plan.ids = plan.ids.filter((id) => !noRoom.includes(id));
  }
  // The scene's own picture (source_image) and its references are separate inputs with separate jobs: the picture gives the shape,
  // the references feed the model. Neither is read to decide the other.
  if (source) put(source.slot, "media_id", scene.source_image || "");
  for (const key of ["first_frame", "last_frame"]) {      // the pictures the clip starts with and ends on (image to video): their own slots, apart from the aspect source
    const frame = rolesAt(slots, `assets.${key}`)[0];
    if (frame) put(frame.slot, "media_id", scene[key] || "");
  }
  const guides = scene.guide_frames || [];                 // the pictures it passes through; a place without one is emptied
  for (let n = 1; n <= MAX_GUIDES; n += 1) {
    const place = rolesAt(slots, `assets.guide_${n}`)[0], g = guides[n - 1];
    if (!place) break;
    put(place.slot, "media_id", g ? g.media : "");
    if (g) { put(place.slot, "at", g.at); put(place.slot, "strength", g.strength); }
  }
  let { overrides, unwired, left } = wireReferences(plan.ids, slots, source ? [source.slot.id] : [], plan.pins, (id) => kinds.get(id));
  for (const [id, fields] of Object.entries(overrides)) raw[id] = { ...raw[id], ...fields };
  // The previous scene's last frame, when Continuity carried one in, is marked: it never takes the number of a picture the person picked,
  // and the prompt enhancer is shown it only when its "last frame" switch says so.
  const lastFrame = carried.find((id) => kinds.get(id) === "image" && !noRoom.includes(id));
  const placeOf = (id) => {
    const slotId = Object.keys(overrides).find((k) => overrides[k].media_id === id), role = ((slots || []).find((x) => x.id === slotId)?.roles || []).find((r) => /^assets\.reference_\d+$/.test(r.at || ""));
    return role ? role.at.slice("assets.".length) : "";
  };
  let noLastFrame = false;
  const lastFrameAt = lastFrame && Object.keys(overrides).find((k) => overrides[k].media_id === lastFrame);
  if (lastFrameAt) raw[lastFrameAt].carried = true;
  for (const e of (slots || []).filter((s) => s.node === "FunUIEnhancePrompt")) {
    if (!lastFrame && ((raw[e.id] || {}).last_frame ?? (e.inputs || {}).last_frame) === true) noLastFrame = true;
    // The conversation is the project's: it says whose rewrite a run was, and with "Send everything into chat" on it is kept up (Reset in the Chat tab starts a new one).
    // The scene goes along only as a label: running it again is a new turn like any other, nothing is removed.
    const chats = ((raw[e.id] || {}).to_chat ?? (e.inputs || {}).to_chat) === true;
    if (chats || project.id) put(e, "conversation", `${project.id || ""}:${(project.editor_settings || {}).enhance_chat_epoch || 0}`);
    if (chats && scene && scene.id) put(e, "scene", String(scene.id));
    // "Pass the rating": the scene's own rating when it is run again (how its last answer was received), else the scene right before when that was rated,
    const on = (name) => ((raw[e.id] || {})[name] ?? (e.inputs || {})[name]) === true;
    if (on("pass_rating") && on("to_chat")) {          // the rating belongs to the conversation: without it nothing is sent
      const all = orderedScenes(project), at = all.findIndex((s) => s.id === scene.id), rated = scene.rating ? scene : (all[at - 1] && all[at - 1].rating ? all[at - 1] : null);      // else only the scene right before: its answer is the one the rating goes after
      const prefix = String((raw[e.id] || {}).rating_prefix ?? (e.inputs || {}).rating_prefix ?? "").trim() || RATING_PREFIX;
      put(e, "rating_scene", rated ? String(rated.id) : "");
      put(e, "rating_line", rated ? (nameOf(rated.rating) ? `${prefix} ${nameOf(rated.rating)}` : NOT_RATED) : "");
    }
  }
  // A reference video is got ready as the project (or the scene) says; with nothing switched on it loads as before.
  const prepare = activeVideoInput(project);
  if (prepare) for (const [id, fields] of Object.entries(overrides)) if (fields.full && fields.media_id && kinds.get(fields.media_id) === "video") raw[id].prepare = videoInputJson(prepare, project, scene);
  // A picked shape that no slot takes would otherwise be ignored without a word.
  if (scene.source_image && !source) { unwired += 1; left.push({ id: scene.source_image, at: "assets.source_image", why: "this pipeline takes no shape from a picture" }); }

  for (const id of noRoom) { unwired += 1; left.push({ id, at: "assets.reference", what: "a carried picture", why: `no reference number is left after the pinned ones (the highest, ${MAX_REFERENCES}, is taken)` }); }
  const prompt = rolesAt(slots, "generation.prompt")[0];
  let failedExpand = false, enhancerSkipped = false;
  // Timed prompts can be written in the scene's own text (so in the global prompt too): a line such as "&30: the new prompt" is taken
  // out of the prompt and joins Streaming's timed prompts, counted from the start of this scene's clip.
  const streamingOn = (slots || []).some((x) => x.module === "streaming" && ((raw[x.id] || {}).enabled ?? (x.inputs || {}).enabled) === true)
    || (slots || []).some((x) => { if (x.node !== "FunUI Settings") return false; const held = (raw[x.id] || {}).settings ?? (x.inputs || {}).settings; try { const t = typeof held === "string" ? JSON.parse(held) : held; const off = (t && t._off) || {}; return !!(t && t.streaming && t.streaming.enabled === true) && off.all !== true && !(off.modules || []).includes("streaming"); } catch { return false; } });
  const { text: sceneText, timed: sceneTimed } = splitTimed(scene.text || "");
  if (prompt) {
    const text = sceneText;
    // The enhancer's "only my own text" mode needs to know where the global prefix and postfix sit in the finished prompt.
    const own = (slots || []).filter((s) => s.node === "FunUIEnhancePrompt" && ((raw[s.id] || {}).scope ?? (s.inputs || {}).scope) === "own");
    const body = typeof words === "string" ? { text: words } : await expand({ ...craft(scene, project, text, prefix), ...(own.length ? { parts: true } : {}) })
      .catch(() => null);         // a failing prompt-craft feature must not block the run: send what was typed
    put(prompt.slot, prompt.role.input, body && typeof body.text === "string" ? body.text : text);
    if (!(body && typeof body.text === "string")) failedExpand = true;
    for (const e of own) {
      if (body && body.parts) { put(e, "head", body.parts.head); put(e, "tail", body.parts.tail); }
      else if (body && typeof body.text === "string") { put(e, "enabled", false); enhancerSkipped = words === undefined; }      // cannot tell the prefix from the text: better no rewrite than a rewrite of the prefix
    }
  }
  // Features that add inputs of their own (a Chat comment for the enhancer, say) say so through a hook: { inputs: {slot: {name: value}}, notes: [text] }.
  const placed = [];
  const notes = failedExpand ? ["The prompt could not be expanded (shortcuts, $variables, anchor, postfix): the text was sent as typed."] : [];
  if (sceneTimed.length && !streamingOn) notes.push("This shot's text has timed lines (like \"&30: ...\"); they change the prompt only with Streaming on, so they were left out.");
  if (noLastFrame) notes.push("The prompt enhancer is set to see the previous scene's last frame, but none is carried into this shot (the first scene, or Continuity is off): it was shown the scene's own pictures.");
  if (enhancerSkipped) notes.push("The prompt enhancer was skipped: the global prefix/postfix could not be told apart from your text here (a shortcut reaches across them).");
  notes.push(...hookNotes);
  // A picture a hook added to the references: where it landed is recorded in the Log (if it found no place, the "did not fit" note says so).
  for (const id of carried) {
    const at = placeOf(id);
    if (at) placed.push({ media_id: id, reference: Number(at.slice("reference_".length)) });
  }
  for (const out of outs) {
    for (const [id, fields] of Object.entries(out.inputs || {})) raw[id] = { ...raw[id], ...fields };
    notes.push(...(out.notes || []));
  }
  // Streaming's timed prompts are prompts too: each line's words get what the scene's prompt gets (anchor and prefix, shortcuts,
  // $variables, postfix). The "30:" in front of a line stays as it is. The setting lives in the menus' settings tree (or on a card of
  // its own where a pipeline gives the feature one).
  const expandTimed = async (typed) => (await Promise.all(String(typed).split("\n").map(async (line) => {
    const m = /^(\s*(?:\d+:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*s?)\s*:\s*)(\S.*)$/.exec(line);
    if (!m) return line;
    const got = await Promise.resolve().then(() => expand(craft(scene, project, m[2], prefix))).catch(() => null);      // the line goes as typed
    return got && typeof got.text === "string" ? `${m[1]}${got.text.replace(/\s*\n\s*/g, " ")}` : line;
  }))).join("\n");
  const withScene = (typed) => [String(typed || ""), ...(streamingOn ? sceneTimed : [])].filter((x) => x.trim()).join("\n");
  for (const slot of (slots || []).filter((x) => x.module === "streaming")) {
    const typed = withScene((raw[slot.id] || {}).timed ?? (slot.inputs || {}).timed ?? "");
    if (typed.trim()) put(slot, "timed", await expandTimed(typed));
  }
  for (const slot of (slots || []).filter((x) => x.node === "FunUI Settings")) {
    const held = (raw[slot.id] || {}).settings ?? (slot.inputs || {}).settings;
    let tree = null;
    try { tree = typeof held === "string" ? JSON.parse(held) : held; } catch { tree = null; }
    const typed = tree && tree.streaming ? withScene(typeof tree.streaming.timed === "string" ? tree.streaming.timed : "") : "";
    if (typed.trim()) put(slot, "settings", JSON.stringify({ ...tree, streaming: { ...tree.streaming, timed: await expandTimed(typed) } }));
  }
  // Keep the actual draw after expansion and input hooks. Re-expanding later can roll different choices.
  const expandedText = prompt ? raw[prompt.slot.id]?.[prompt.role.input] : undefined;
  return { inputs: raw, expandedText, unwired, left, noPrompt: !prompt, notes, placed };
}
