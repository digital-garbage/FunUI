// The settings a video was made with travel inside its file (client/recipe.py). This is the page's half: what it says about the prompt when a run
// starts, and how the prompt, the length and the size come back into a project.
import { craft, splitTimed } from "../generate/inputs.js";
import { addScene } from "../../shell/edits.js";
import { anchorOf, effFrames } from "../../shell/scenes.js";

/** On unless the project switched it off (Editor settings). */
export const keepsRecipe = (project) => ((project && project.editor_settings) || {}).video_recipe !== false;

const flat = (s) => String(s || "").replace(/\s+/g, " ").trim();
const joined = (parts) => parts.map((x) => String(x || "").trim()).filter(Boolean).join(" ");
const postfixOf = (p) => (p.postfix_enabled === false ? "" : String(p.postfix || "").trim());

function timedLines(slots) {
  for (const s of slots || []) {
    if (s.module === "streaming") return String((s.inputs || {}).timed || "");
    if (s.node !== "FunUI Settings") continue;
    try { const tree = JSON.parse(s.inputs.settings || "{}"); if (tree.streaming && typeof tree.streaming.timed === "string") return tree.streaming.timed; } catch { /* not readable: no lines */ }
  }
  return undefined;
}

/** The prompt as it was typed, next to the one that was sent: only while the first says all of the second. Where a shortcut or a $variable
 *  put other words in, they may draw something else next time, and only the sent prompt makes the same video. */
export function typedOf({ project, scene, slots, sent, before = [] }) {
  const { text } = splitTimed(scene.text), { anchor } = craft(scene, project, text, before), postfix = postfixOf(project);
  if (typeof sent !== "string" || flat(joined([anchor, text, postfix])) !== flat(sent)) return undefined;
  const timed = timedLines(slots);
  return { text: scene.text || "", anchor, postfix, ...(timed === undefined ? {} : { timed }) };
}

/** Put what a video says about itself (`told`, from the server) into the project: its prompt and length into scene `id` (none of that id: a new scene at the end), its size
 *  and negative prompt into the project. `before(scene, project)`: what references put before the prompt.
 *  -> { scene, added, postfixOff } */
export function putRecipe(p, id, told, before = () => []) {
  let scene = (p.scenes || []).find((s) => s.id === id);
  const added = !scene;
  if (added) scene = addScene(p);
  const typed = told.typed || {}, front = joined(before(scene, p)), now = joined([front, anchorOf(scene, p)]), tail = postfixOf(p);
  let text = typed.text, want = typed.anchor || "", post = typed.postfix || "";
  if (typeof text !== "string") {                       // only the finished prompt is known: what the project adds by itself comes off it again
    text = String(told.prompt || "").trim();
    if (now && text.startsWith(now)) { want = now; text = text.slice(now.length).trim(); } else if (front && text.startsWith(front)) { want = front; text = text.slice(front.length).trim(); }
    if (tail && text.endsWith(tail)) { post = tail; text = text.slice(0, -tail.length).trim(); }
  }
  if (want !== now) scene.anchor = (front && want.startsWith(front) ? want.slice(front.length) : want).trim();
  let postfixOff = false;
  if (post !== tail) {                                  // the postfix is every scene's: this video's own goes into its text, and the project's is switched off
    if (post) { const { text: body, timed } = splitTimed(text); text = [joined([body, post]), ...timed.map((l) => `&${l}`)].join("\n"); }
    if (tail) { p.postfix_enabled = false; postfixOff = true; }
  }
  scene.text = text;
  if (told.length > 1 && effFrames(scene, p) !== told.length) Object.assign(scene, { frames_mode: "custom", frames: told.length });
  if (told.width && told.height) p.video = { ...(p.video || {}), width: told.width, height: told.height };
  if (told.takes_negative) p.negative = told.negative || "";
  return { scene, added, postfixOff };
}
