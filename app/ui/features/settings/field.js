// One control for one module setting ({type, min, max, step, options, ui, hint, unit, default, when}). Engine settings
// and anything else that edits the module-values tree draw their rows through here.
import { composer as c } from "../../composer/composer.js";
import { clampBlocks } from "../../shell/blocks.js";
import { stepDecimals } from "../../composer/panel.js";

export { clampBlocks };

/** A `when` clause names sibling settings on the same module that must hold a value for the row to show. */
export const whenSatisfied = (values, id, when) => !when || Object.entries(when).every(([k, v]) => (Array.isArray(v) ? v : [v]).includes((values[id] || {})[k]));

/** What a file setting's "Choose file…" does: the browser's own chooser, the file stored with the project's media, and the value
 *  `media:<id>` that the computer running FunUI turns back into that file. Returns the value, or null when nothing was chosen. */
export const chooser = (app) => async (accept) => {
  const file = await app.dom.pickFile(accept);
  if (!file) return null;
  const res = await app.api.uploadMedia([file]);
  const got = (res.media || [])[0];
  if (!got) throw new Error((res.problems || [])[0] || "The file was not kept.");
  return `media:${got.id}`;
};

export function settingRow(id, name, spec, values, onChange, blocks = null, choose = null) {
  const label = spec.label || name;
  const fits = spec.model_blocks && Number.isInteger(blocks) && blocks > 0;
  const hint = (spec.hint ? spec.hint + (spec.unit ? ` (${spec.unit})` : "") : spec.unit || "") + (fits ? ` This model has blocks 0-${blocks - 1}.` : "");
  const now = values[id] && values[id][name];
  const value = now !== undefined ? now : spec.default;
  // A select hands back text; an option declared as a number (How many, Block size) is stored as that number.
  const asOption = (v) => (spec.type === "enum" ? ((spec.options || []).find((o) => String(o.value) === String(v)) || { value: v }).value : v);
  const set = (v) => onChange(id, name, fits && typeof v === "string" ? clampBlocks(v, blocks) : asOption(v));
  let control;
  if (spec.type === "bool") return c.toggle.default({ label, hint, checked: Boolean(value), disabled: spec.disabled, onChange: set });       // a toggle carries its own label and hint
  if (spec.type === "int" || spec.type === "float") {
    // `max_from`: a sibling setting caps this one (a part of a chunk can be no longer than the chunk), so the slider ends there.
    const capped = spec.max_from ? Number(((values[id] || {})[spec.max_from]) ?? spec.max_from_default) : NaN;
    if (Number.isFinite(capped)) spec = { ...spec, max: Math.min(spec.max ?? capped, capped) };
    const slider = (spec.ui || "slider") === "slider" && spec.min != null && spec.max != null;
    const step = spec.step ?? (spec.type === "int" ? 1 : 0.01);
    // `estimate: "latent_seconds"`: the value counts latent frames of video; the readout also says how many seconds they make (H3 plays 24 frames a second;
    // the first latent frame of each block of 5 is 1 video frame and every other one is 4, a part block counting the same: the sampler's own mapping).
    const unit = spec.estimate === "latent_seconds" ? (n) => ` ≈ ${((4 * n - 3 * Math.ceil(n / 5)) / 24).toFixed(1)} s` : "";
    control = slider ? c.slider.readout({ label, value, unit, min: spec.min, max: spec.max, step, precision: spec.type === "int" ? 0 : (spec.precision ?? stepDecimals(step)), onCommit: set })
      : c.number.md({ label, value, min: spec.min, max: spec.max, step, precision: spec.type === "int" ? 0 : undefined, onChange: set });
  } else if (spec.type === "enum") control = c.select.md({ label, value, options: (spec.options || []).map((o) => ({ value: o.value, label: o.label || String(o.value) })), onChange: set });
  else if (spec.type === "color") control = c.color.swatch({ label, value: value || undefined, onChange: set });
  else if (spec.type === "path" && choose) {
    const shown = typeof value === "string" && value.startsWith("media:") ? "A picture kept with FunUI" : value || "";
    const input = c.input.md({ label, value: shown, onCommit: (v) => set(v === "A picture kept with FunUI" ? value : v) });
    const pick = c.button.sm({ label: "Choose file…", tone: "ghost", onClick: async () => {
      try { const got = await choose(spec.accept || "image/*"); if (got) set(got); } catch (err) { c.toast.warn({ text: `Could not use that file: ${err.message}` }); }
    } });
    control = c.region.stack({ gap: "xs", children: [input, pick] });
  } else control = (spec.type === "multiline" ? c.textarea.md({ label, value: value || "", rows: 3, onCommit: set }) : c.input.md({ label, value: value || "", onCommit: set }));
  return c.settingsRow.default({ label, hint, control });
}
