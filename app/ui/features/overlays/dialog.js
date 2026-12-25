// The window that makes or edits one overlay. Nothing changes in the project until Save / Add.
import { composer as c } from "../../composer/composer.js";
import { sizes } from "../../shell/bin.js";
import { FONTS, TEXT_DEFAULTS } from "../../shell/overlays.js";

const field = (label, control, hint, more) => c.field.default({ label, hint, control, ...more });
const options = (list) => list.map((v) => ({ value: v, label: v[0].toUpperCase() + v.slice(1) }));
const measured = (width) => `Counted on a picture ${width} pixels wide. It grows and shrinks with the size of the final video.`;

// Each form is drawn again when a switch in it turns, so what the switch controls is live or greyed at once.
function textForm(s, width, again) {
  const num = (label, key, min, max, step, more = {}) => field(label, c.number.md({ label, value: s[key], min, max, step, onChange: (v) => { s[key] = v; if (more.turns) again(); } }), more.hint);
  const tog = (label, key, turns) => c.toggle.default({ label, checked: Boolean(s[key]), onChange: (v) => { s[key] = v; if (turns) again(); } });
  const col = (label, key, off) => field(label, c.color.swatch({ label, value: s[key], disabled: off, onChange: (v) => { s[key] = v; } }), undefined, { place: "beside", under: off !== undefined });
  const part = (label, key, off) => field(label, c.slider.readout({ label, value: s[key], min: 0, max: 1, step: 0.05, precision: 2, disabled: off, onCommit: (v) => { s[key] = v; } }), undefined, { under: off !== undefined });
  return [
    c.inset.group({ label: "Text", rows: [
      field("Text", c.textarea.md({ label: "Text", value: s.text, rows: 3, onInput: (v) => { s.text = v; } })),
      field("Font", c.select.md({ label: "Font", value: s.font_family, options: options(FONTS), onChange: (v) => { s.font_family = v; } })),
      num("Font size (px)", "font_size", 8, 400, 1, { hint: measured(width) }),
      col("Colour", "color"), part("Opacity", "opacity"), tog("Bold", "bold"), tog("Italic", "italic"),
      field("Alignment", c.segmented.md({ label: "Alignment", value: s.text_align, options: options(["left", "center", "right"]), onChange: (v) => { s.text_align = v; } })),
      num("Line spacing", "line_spacing", 0.8, 3, 0.1)] }),
    c.inset.group({ label: "Outline", rows: [num("Outline width (px)", "stroke_width", 0, 40, 1, { turns: true, hint: "0: no outline." }), col("Outline colour", "stroke_color", !(s.stroke_width > 0))] }),
    c.inset.group({ label: "Shadow", rows: [tog("Shadow", "shadow", true), col("Shadow colour", "shadow_color", !s.shadow)] }),
    c.inset.group({ label: "Background box", rows: [tog("Background box", "bg_enabled", true), col("Box colour", "bg_color", !s.bg_enabled), part("Box opacity", "bg_opacity", !s.bg_enabled)] }),
  ];
}

function imageForm(s, bin, width, again) {
  const kept = s.keep_aspect !== false, shape = sizes.get(s.media_ref);
  const fits = () => (shape ? Math.max(8, Math.round(s.width_px * shape[1] / shape[0])) : s.width_px);       // the height the picture's own proportions give
  return [
    c.inset.group({ label: "Picture", rows: [
      field("Picture", c.select.md({ label: "Picture", value: s.media_ref || "", options: [{ value: "", label: "Choose a picture…" }, ...(s.media_ref && !bin.some((m) => m.id === s.media_ref) ? [{ value: s.media_ref, label: "(no longer in the media bin)" }] : []), ...bin.map((m) => ({ value: m.id, label: m.name }))],
        onChange: (v) => { s.media_ref = v; s.label = (bin.find((m) => m.id === v) || {}).name || "Image"; again(); } }), bin.length ? undefined : "The media bin has no pictures yet."),
      field("Opacity", c.slider.readout({ label: "Opacity", value: s.opacity ?? 1, min: 0, max: 1, step: 0.05, precision: 2, onCommit: (v) => { s.opacity = v; } })),
      c.toggle.default({ label: "Flip left-right", checked: Boolean(s.flip_h), onChange: (v) => { s.flip_h = v; } }),
      c.toggle.default({ label: "Flip upside down", checked: Boolean(s.flip_v), onChange: (v) => { s.flip_v = v; } })] }),
    c.inset.group({ label: "Size", rows: [
      field("Width (px)", c.number.md({ label: "Width", value: s.width_px, min: 8, step: 1, precision: 0, onChange: (v) => { s.width_px = v; if (kept) again(); } }), measured(width)),
      c.toggle.default({ label: "Keep the picture's proportions", hint: "On: the height follows from the width.", checked: kept, onChange: (v) => { s.keep_aspect = v; if (!v) s.height_px = fits(); again(); } }),
      field("Height (px)", c.number.md({ label: "Height", value: kept ? fits() : s.height_px ?? fits(), min: 8, step: 1, precision: 0, disabled: kept, onChange: (v) => { s.height_px = v; } }), undefined, { under: true })] }),
  ];
}

/** kind "text"|"image", `existing` an overlay (edit) or null (new), `bin` the pictures to choose from.
 *  `onSave(patch)` runs once with the chosen values; the window closes after it. */
export function openDialog({ kind, existing, bin = [], projectWidth = 768, onSave }) {
  const s = kind === "text" ? { ...TEXT_DEFAULTS, text: "Title", ...(existing || {}) } : { width_px: Math.round(projectWidth * 0.35), keep_aspect: true, opacity: 1, ...(existing || {}) };
  const timing = existing ? [c.inset.group({ label: "Time", rows: [
    field("Starts at (s)", c.number.md({ label: "Starts at", value: existing.start_sec, min: 0, step: 0.1, precision: 2, onChange: (v) => { s.start_sec = v; } })),
    field("Shown for (s)", c.number.md({ label: "Shown for", value: s.duration_sec ?? 3, min: 0.1, step: 0.1, precision: 2, onChange: (v) => { s.duration_sec = v; } }))] })] : [];
  const body = c.region.stack({ gap: "md" });
  const placed = c.hint.default({ text: `${existing ? "To move it, drag it" : "Once it is added, drag it"} on the preview to its place, and drag its corner to make it larger or smaller.` });
  const draw = () => body.set([placed, ...(kind === "text" ? textForm(s, projectWidth, draw) : imageForm(s, bin, projectWidth, draw)), ...timing]);
  draw();
  const save = () => {
    if (kind === "image" && !s.media_ref) return c.toast.warn({ text: "Choose a picture first." });
    if (kind === "text") s.text = String(s.text || "").trim() || "Title";       // what the render would draw anyway
    onSave(s);
    win.close("done");
  };
  const win = c.modal.generic({ title: `${existing ? "Edit" : "Add"} ${kind} overlay`, size: "md", body });
  win.setFooter({ actions: [c.button.sm({ label: "Cancel", tone: "ghost", onClick: () => win.close("cancel") }), c.button.sm({ label: existing ? "Save" : "Add", tone: "primary", onClick: save })] });
  return win;
}
