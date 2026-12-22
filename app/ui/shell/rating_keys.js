// The names ratings are learned under: a Taste key the person typed, or a record of its own for each model file.

/** The Taste key of the open project, "" when none is typed. */
export const typedKey = (ps) => String(((ps.currentValues() || {}).taste || {}).key || "").trim();

/** Whether a feature that is switched on learns under a typed Taste key only. */
export function needsKey(ps) {
  const values = ps.currentValues() || {};
  return ps.activeModules().some((m) => m.needs_key && (values[m.id] || {}).enabled === true && ps.useful(m));
}

/** -> { automatic(key), model(key) }: whether a key is a model file's own record, and which file that is ("" when the file is not here). */
export function modelRecords(ps) {
  const files = ps?.activeModules?.().find((m) => m.id === "attention_steering")?.ratingKeys || {};
  const model = (key) => Object.keys(files).find((name) => files[name] === key) || "";
  return { model, automatic: (key) => /^H3-focus-[a-f0-9]{20}$/.test(key) || Boolean(model(key)) };
}
