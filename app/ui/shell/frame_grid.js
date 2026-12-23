// The frame counts the current model can make: the pipeline's Length role carries the model's own [step, base] (MiniMax H3:
// 17k+5, so 22, 39, 56 …), else they are read from the node's length input (min + step). No family is named here.
const specs = {};
let specsOf = "";          // the model `specs` were read for

/** The model family picked in the pipeline ("" when it has none): the forms of the steps differ by model. */
export const familyOf = (slots) => ((slots || []).find((s) => s.node === "FunUI Model")?.inputs || {}).family || "";
const frameInputs = (slots) => (slots || []).flatMap((s) => (s.roles || []).filter((r) => r.drives === "frames" && r.input).map((r) => ({ node: s.node, input: r.input })));

const lengthRoles = (slots) => (slots || []).flatMap((s) => (s.roles || []).filter((r) => r.drives === "frames" && r.input));

/** The rate the model itself makes clips at, or null when the pipeline does not say. */
export const modelRate = (slots) => (lengthRoles(slots).find((r) => r.fps > 0) || {}).fps || null;

/** {step, base} of the strictest frames input, or null when none steps by more than 1 (or its node is not described yet). */
export function gridOf(slots) {
  let best = null;
  for (const r of lengthRoles(slots)) if (Array.isArray(r.grid) && r.grid[0] > 1 && (!best || r.grid[0] > best.step)) best = { step: r.grid[0], base: r.grid[1] || 0, fps: null };
  if (best) return best;
  for (const { node, input } of frameInputs(slots)) {
    const w = ((specs[node] || {}).widgets || []).find((x) => x.name === input);
    const step = w && Number(w.step), min = w ? Number(w.min) || 0 : 0;
    if (step > 1 && (!best || step > best.step)) best = { step, base: ((min % step) + step) % step, fps: null };
  }
  return best;
}

/** Asks for the length inputs' node descriptions not known yet. -> true when something new was learned. */
export async function learnGrid(api, slots) {
  if (familyOf(slots) !== specsOf) { specsOf = familyOf(slots); Object.keys(specs).forEach((n) => delete specs[n]); }
  const missing = [...new Set(frameInputs(slots).map((f) => f.node))].filter((n) => n && !(n in specs));
  if (!missing.length || !api || !api.describeNodes) return false;
  try { Object.assign(specs, (await api.describeNodes(missing, false, specsOf)).nodes || {}); } catch { missing.forEach((n) => { specs[n] = null; }); }
  return true;
}

/** The size clips are generated at, as Width and Height show it: the project's own numbers, else the pipeline's; else what the project file holds. -> [width, height] */
export function sizeOf(project, slots, unknown = [768, 512]) {
  const open = project || {};
  const side = (name) => {
    for (const s of slots || []) for (const r of s.roles || []) {
      if (r.at !== "project.video" || !r.input || !new RegExp(name, "i").test(r.input)) continue;
      const v = (open.video || {})[r.input] ?? (s.inputs || {})[r.input];
      if (Number.isInteger(v) && v > 0) return v;
    }
    return null;
  };
  const w = side("width"), h = side("height");
  return w && h ? [w, h] : [open.width || unknown[0], open.height || unknown[1]];
}

/** Whether the model on the page makes pictures, not clips: its parts take no length and no rate. False while they are not known yet.
 *  Frames and FPS then say how long a picture stays on the timeline. */
export const makesPictures = (slots) => Boolean(slots && slots.length) && !slots.some((s) => (s.roles || []).some((r) => r.drives === "frames" || r.drives === "fps"));

/** Whether the model on the page takes reference pictures, clips or sounds: one of its parts has a place for them. */
export const takesReferences = (slots) => (slots || []).some((s) => (s.roles || []).some((r) => /^assets\.reference_/.test(r.at || "")));
