// One control for one module setting ({type, min, max, step, options, ui, hint, unit, default, when}). Engine settings
// and anything else that edits the module-values tree draw their rows through here.
import { composer as c } from "../../composer/composer.js";
import { stepDecimals } from "../../composer/panel.js";


/** A `when` clause names sibling settings on the same module that must hold a value for the row to show. */
export const whenSatisfied = (values, id, when) => !when || Object.entries(when).every(([k, v]) => (Array.isArray(v) ? v : [v]).includes((values[id] || {})[k]));

/** The rows of one module's settings, [[name, spec]]. A setting whose switch is off stays in its place and is greyed out (`disabled`), so what the
 *  feature offers can be seen before it is on. One that belongs to another choice (another mode) is left out. `off`: the whole module does not run.
 *  `needs_any` names switches of which one must be on for the setting to count. */
export const settingsShown = (values, id, settings, off = false) => {
  const mine = values[id] || {}, isOff = ([k, v]) => v === true && !mine[k];
  let above = "";                                  // the switch the rows here belong to: a line parts two options, not a switch and what it brings
  const parents = (when) => Object.entries(when || {}).filter(([k, v]) => v === true && k !== "enabled").map(([k]) => k);
  return Object.entries(settings || {}).flatMap(([name, spec]) => {
    const unmet = Object.entries(spec.when || {}).filter(([k, v]) => !(Array.isArray(v) ? v : [v]).includes(mine[k] ?? (settings[k] || {}).default));
    if (!unmet.every(isOff)) return [];
    const idle = Boolean(spec.needs_any) && !spec.needs_any.some((k) => mine[k] ?? (settings[k] || {}).default);
    const first = above === "enabled";       // the module's own switch heads its first setting
    const under = first || (Boolean(above) && parents(spec.when).includes(above));
    if (!under || first) above = name;
    return [[name, { ...spec, ...(under ? { under } : {}), ...(off || unmet.length || idle ? { disabled: true } : {}) }]];
  });
};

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

/** Whether each Generate picks its own seed. The Seed box is shown only when it is the one used. */
export const seedMode = (p, redraw) => {
  const fresh = p.pref("random_seed", true) !== false;
  return c.toggle.default({ label: "New seed every Generate", hint: fresh ? "Each Generate picks a random seed. Switch it off to type a Seed and repeat a clip." : "Every Generate uses the Seed below: same settings, same clip. Takes ×N still use fresh seeds.",
    checked: fresh, onChange: (v) => { p.setPref("random_seed", v); redraw(); } });
};

/** Few-step brings its own steps and sampler: said where those are set. */
export const stepsNote = (ps) => (ps.activeModules?.() || []).some((m) => m.id === "few_step") && !ps.allOff?.() && (ps.currentValues().few_step || {}).enabled
  ? c.banner.info({ text: "Few-step is on and uses its own steps and sampler: Steps, Sampler, Schedule and Streaming's Steps per chunk are not used." }) : null;

export function settingRow(id, name, spec, values, onChange, choose = null) {
  const label = spec.label || name;
  const hint = (spec.hint ? spec.hint + (spec.unit ? ` (${spec.unit})` : "") : spec.unit || "");
  const now = values[id] && values[id][name];
  const value = now !== undefined ? now : spec.default;
  // A select hands back text; an option declared as a number (How many, Block size) is stored as that number.
  const asOption = (v) => (spec.type === "enum" ? ((spec.options || []).find((o) => String(o.value) === String(v)) || { value: v }).value : v);
  const set = (v) => onChange(id, name, asOption(v));
  let control;
  if (spec.type === "bool" && spec.ui === "toggleButton") {
    const button = c.button.sm({ label: (value ? spec.on_label : spec.off_label) || label, disabled: spec.disabled,
      tone: value ? "primary" : "neutral", onClick: () => set(!value) });
    button.node.setAttribute("aria-pressed", String(Boolean(value)));
    return c.settingsRow.default({ label, hint, control: button, under: spec.under });
  }
  if (spec.type === "bool") return c.toggle.default({ label, hint, checked: Boolean(value), disabled: spec.disabled, under: spec.under, onChange: set });       // a toggle carries its own label and hint
  if (spec.type === "int" || spec.type === "float") {
    // `max_from`: a sibling setting caps this one (a part of a chunk can be no longer than the chunk), so the slider ends there.
    const capped = spec.max_from ? Number(((values[id] || {})[spec.max_from]) ?? spec.max_from_default) : NaN;
    if (Number.isFinite(capped)) spec = { ...spec, max: Math.min(spec.max ?? capped, capped) };
    const slider = (spec.ui || "slider") === "slider" && spec.min != null && spec.max != null;
    const step = spec.step ?? (spec.type === "int" ? 1 : 0.01);
    // `estimate: "latent_seconds"`: the value counts latent frames of video; the readout also says how many seconds they make (H3 plays 24 frames a second;
    // the first latent frame of each block of 5 is 1 video frame and every other one is 4, a part block counting the same: the sampler's own mapping).
    const unit = spec.estimate === "latent_seconds" ? (n) => ` ≈ ${((4 * n - 3 * Math.ceil(n / 5)) / 24).toFixed(1)} s` : "";
    control = slider ? c.slider.readout({ label, value, unit, disabled: spec.disabled, min: spec.min, max: spec.max, step, precision: spec.type === "int" ? 0 : (spec.precision ?? stepDecimals(step)), onCommit: set })
      : c.number.md({ label, value, disabled: spec.disabled, min: spec.min, max: spec.max, step, precision: spec.type === "int" ? 0 : undefined, onChange: set });
  } else if (spec.type === "enum") control = c.select.md({ label, value, disabled: spec.disabled, options: (spec.options || []).map((o) => ({ value: o.value, label: o.label || String(o.value) })), onChange: set });
  else if (spec.type === "color") control = c.color.swatch({ label, disabled: spec.disabled, value: value || undefined, onChange: set });
  else if (spec.type === "path" && choose) {
    const shown = typeof value === "string" && value.startsWith("media:") ? "A picture kept with FunUI" : value || "";
    const input = c.input.md({ label, disabled: spec.disabled, value: shown, onCommit: (v) => set(v === "A picture kept with FunUI" ? value : v) });
    const pick = c.button.sm({ label: "Choose file…", disabled: spec.disabled, tone: "ghost", onClick: async () => {
      try { const got = await choose(spec.accept || "image/*"); if (got) set(got); } catch (err) { c.toast.warn({ text: `Could not use that file: ${err.message}` }); }
    } });
    control = c.region.stack({ gap: "xs", children: [input, pick] });
  } else control = (spec.type === "multiline" ? c.textarea.md({ label, disabled: spec.disabled, value: value || "", rows: 3, onCommit: set }) : c.input.md({ label, disabled: spec.disabled, value: value || "", onCommit: set }));
  return c.settingsRow.default({ label, hint, control, under: spec.under });
}
