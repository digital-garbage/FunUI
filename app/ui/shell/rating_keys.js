// The Taste key ratings are learned under, and the one way to delete what was learned, wherever the button stands.
import { composer as c } from "../composer/composer.js";

/** The Taste key of the open project: the one typed in the settings, else "default". */
export const tasteKey = (ps) => String(((ps?.currentValues?.() || {}).taste || {}).key || "").trim() || "default";

async function gone(title, message, work) {
  if (!(await c.modal.dialogue({ title, message: `${message} This cannot be undone.`, tone: "danger", confirmLabel: "Delete" }).result)) return false;
  try { await work(); } catch (err) { c.toast.warn({ text: err.message }); return false; }
  return true;
}

/** Deletes what one feature learned under one key, after asking. -> whether it is gone. */
export const deleteKind = (app, key, kind, title) => gone("Delete what was learned?",
  `Forget everything ${title} learned under the Taste key “${key}”, in all projects on this computer? The encoded form of your past prompts goes too. The key's other learning and your scene ratings stay.`,
  () => app.api.clearTasteKind(key, kind));

/** Deletes a whole key, after asking. -> whether it is gone. */
export const deleteKey = (app, key) => gone("Delete Taste key?",
  `Forget everything all features learned under “${key}”, in all projects on this computer? The encoded form of your past prompts goes too. Your scene ratings stay.`,
  () => app.api.deleteTasteKey(key));
