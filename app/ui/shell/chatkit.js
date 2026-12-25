// Small helpers the chat and the helper windows share.
import { familyOf } from "./frame_grid.js";
import { RULE_LABELS } from "./editrequest.js";

/** The engine model a chat runs on: the one set, or the file picked from the backend's list (an older project's saved encoder runs the same way). */
export const engineOf = (inp) => String(inp.engine_model || "").trim() || (inp.encoder_file ? `comfy:${inp.encoder_file}` : "");

/** The enhancer's runs that are this project's to show: its own, and those from before runs named their project. */
export function ownRuns(runs, project) {
  const id = String((project && project.id) || "");
  return (runs || []).filter((r) => { const by = r.project || String(r.conversation || "").split(":")[0]; return !by || by === id; });
}

/** The nearest ancestor that scrolls (the Composer window's body). */
export function scrollParent(node) {
  if (typeof getComputedStyle !== "function") return null;
  for (let n = node.parentElement; n; n = n.parentElement) { const o = getComputedStyle(n).overflowY; if (o === "auto" || o === "scroll") return n; }
  return null;
}

/** The model and the selected scene, as far as the built-in instructions depend on them: [family, the scene gives it a picture]. */
export function madeBy(app) {
  const ps = app.pipeline, scene = app.project && app.project.selected;
  return [familyOf(ps && (ps.view || ps.slots) ? (ps.view || ps.slots)() : []), Boolean(scene && (scene.first_frame || (scene.references || []).length))];
}

/** Every rule the model may edit, as the text in force now: the person's own, else the built-in one. */
export async function rulesOf(app, inp, ratingPrefix = "") {
  const d = (await app.api.enhancerDefaults(...madeBy(app)).catch(() => null)) || {}, style = inp.style || "default";
  const built = { ...(d.prompts || {}), instructions: (d.styles || {})[style] || d.instructions || "", reference_intro: d.reference_intro || "", rating_prefix: ratingPrefix };
  return Object.fromEntries(Object.keys(RULE_LABELS).map((k) => [k, String(inp[k] || built[k] || "")]).filter(([, v]) => v));
}


// The server counts characters as code points; a string's own length counts UTF-16 units: this cuts n code points off the end.
export const dropEnd = (text, n) => { const all = Array.from(String(text || "")); return all.slice(0, Math.max(all.length - (Number(n) || 0), 0)).join(""); };
