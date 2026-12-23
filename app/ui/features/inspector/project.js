// The Project tab: what the whole project makes.
import { composer as c } from "../../composer/composer.js";
import { anchorOf, DRIVEN, isVideoClip, segments, snapFrames } from "../../shell/scenes.js";
import { gridOf, modelRate, offersLength, sizeOf } from "../../shell/frame_grid.js";
import { card, group } from "./scene.js";
import { projectVideoInput } from "./videoinput.js";
import { fold } from "./fold.js";
import { settingRow, whenSatisfied } from "../settings/field.js";

const BASES = [{ value: "short", label: "Short side" }, { value: "long", label: "Long side" }, { value: "area", label: "Pixel count" }];
const BASIS_HINT = { short: "What Width and Height set for a clip made from a picture. With Short side: the clip's shorter side is the smaller of Width and Height; the scene's picture sets the shape. 1024 × 1024 and a 16:9 picture make 1824 × 1024.",
  long: "What Width and Height set for a clip made from a picture. With Long side: the clip's longer side is the larger of Width and Height; the scene's picture sets the shape. 1024 × 1024 and a 16:9 picture make 1024 × 576.",
  area: "What Width and Height set for a clip made from a picture. With Pixel count only: the clip has about Width × Height pixels; the scene's picture sets the shape. 1024 × 1024 and a 16:9 picture make 1376 × 768." };

/** For a model that fits the scene picture's shape to Width and Height: what those two numbers mean. */
const basis = (p, slots) => (slots || []).some((s) => (s.roles || []).some((r) => r.at === "project.resolution_basis")) ? c.field.default({ label: "Fit size to", hint: BASIS_HINT[p.project.resolution_basis] || BASIS_HINT.short,
  control: c.select.md({ label: "Fit size to", options: BASES, value: BASES.some((b) => b.value === p.project.resolution_basis) ? p.project.resolution_basis : "area", onChange: (v) => p.setField("resolution_basis", v) }) }) : null;

/** For a pipeline that fits the start picture to the clip's shape: crop, pad or stretch (every such pipeline reads this one setting). */
const FITS = [{ value: "crop", label: "Crop" }, { value: "pad", label: "Pad" }, { value: "stretch", label: "Stretch" }];
const pictureFit = (p, slots) => (slots || []).some((s) => (s.roles || []).some((r) => r.at === "project.picture_fit")) ? c.field.default({ label: "Start picture fit", hint: "When the start picture's shape differs from the clip's: Crop cuts what overflows, Pad keeps the whole picture with black bars, Stretch fills the clip and changes the picture's shape.",
  control: c.select.md({ label: "Start picture fit", options: FITS, value: FITS.some((f) => f.value === p.project.picture_fit) ? p.project.picture_fit : "crop", onChange: (v) => p.setField("picture_fit", v) }) }) : null;

// What the pipeline lets the project decide (width, length, rate...): one whole-number control per slot input
// that declares the role. A role that `drives` length or rate edits the number the timeline draws.
const lengthHint = (open, now, grid) => `How long each scene is, in frames: ${now} frames at ${open.frame_rate || 25} FPS are ${(now / (open.frame_rate || 25)).toFixed(1)} seconds.${grid ? " The model makes only some lengths: the arrows step through them, and a typed number moves to the nearest." : ""}`;
const fpsHint = (slots) => `Frames per second.${modelRate(slots) ? ` This model is made for ${modelRate(slots)}.` : ""} The same length in frames plays shorter at a higher number.`;
const videoControls = (p, slots, free) => (slots || []).flatMap((slot) => (slot.roles || []).filter((r) => r.at === "project.video" && r.input).map((role) => {
  const field = DRIVEN[role.drives];
  const now = field ? p.project[field] : p.video[role.input] ?? p.video[role.was] ?? (slot.inputs || {})[role.input];
  if (!Number.isInteger(now)) return null;                  // the project file keeps whole numbers only
  const label = role.label || role.input, grid = role.drives === "frames" ? gridOf(slots) : null, sides = !free && Array.isArray(role.sides) ? role.sides : null;
  // On a model with a frame grid the arrows walk it (H3: 22, 39, 56 …) and a typed number lands on it: what runs is what shows.
  return { key: field || role.input, label, now, field: c.field.default({ label, hint: role.drives === "frames" ? lengthHint(p.project, now, grid) : role.drives === "fps" ? fpsHint(slots) : sides ? `This model takes multiples of ${sides[0]} from ${sides[1]} to ${sides[2]}; other numbers snap to the nearest.` : undefined,
    control: c.number.md({ label, min: grid ? grid.step + grid.base : sides ? sides[1] : 1, max: sides ? sides[2] : role.drives === "fps" ? 1000 : 16384, step: grid ? grid.step : sides ? sides[0] : 1, precision: 0, value: now,
      snap: grid ? (v) => snapFrames(v, "round", grid) : sides ? (v) => Math.round(v / sides[0]) * sides[0] : undefined, onChange: (v) => (field ? p.setField(field, v) : p.setVideo(role.input, v)) }) }) };
}).filter(Boolean)).filter((r, i, all) => all.findIndex((x) => x.key === r.key) === i);

const num = (p, label, key, fallback) => ({ key, label, field: c.field.default({ label, control: c.number.md({ label, min: 1, max: key === "frame_rate" ? 1000 : 16384, step: 1, precision: 0,
  value: p.project[key] || fallback, onChange: (v) => p.setField(key, v) }) }) });

/** What each shot's prompt becomes at generation (anchor + shortcuts + $variables + postfix), asked for on demand. */
function splitPreview(p, api) {
  const out = c.region.stack({ gap: "xs" });
  const show = async () => {
    out.set([c.hint.busy({ text: "Working…" })]);
    try {
      const open = p.project, roots = open.scenes.filter((s) => !s.excluded && !(s.cut_offset_frames > 0) && !(s.source && s.source.type === "video"));
      const lines = await Promise.all(roots.map(async (s, i) => ({ n: open.scenes.indexOf(s) + 1, text: (await api.expandPrompt({ text: s.text || "", anchor: anchorOf(s, open), postfix: open.postfix, postfix_enabled: open.postfix_enabled, variables: open.variables, shot_numbers: (((p.project || {}).editor_settings || {}).shot_numbers === true) })).text })));
      out.set(lines.length ? lines.map((l) => c.field.default({ label: `S${l.n}`, control: c.text.sm({ text: l.text || "(empty)" }) })) : [c.hint.default({ text: "No scenes to preview." })]);
    } catch (err) { out.set([c.hint.default({ text: `Could not build the preview: ${err.message}` })]); }
  };
  return c.region.stack({ gap: "xs", children: [c.button.sm({ label: "Refresh preview", tone: "ghost", onClick: show }), out] });
}

/** The final render's size can come from the first clip, the project, or any rendered clip's own. */
function sizes(open, slots) {
  const rendered = segments(open).filter((s) => s.kind === "scene" && !s.scene.excluded && (open.scene_renders || {})[s.scene.id]);
  const list = [{ value: "", label: "The first clip's own size" }, { value: "project", label: `The project's size (${sizeOf(open, slots).join("×")})` },
    ...rendered.map((s, i) => ({ value: s.scene.id, label: `Clip ${i + 1}'s own size` }))];
  if (open.export_size_from && !list.some((o) => o.value === open.export_size_from)) list.push({ value: open.export_size_from, label: "A clip that is no longer here (the first clip is used)" });
  return list;
}

/** Scenes set to Custom length ignore the project's length: say so, and offer to put them back. */
function custom(p, open, name) {
  const gen = open.scenes.filter((s) => !isVideoClip(s)), over = gen.filter((s) => s.frames_mode === "custom");
  if (!over.length) return [];
  return [c.banner.warn({ text: over.length >= gen.length ? `${name} changes no scene: ${over.length === 1 ? "the only one has" : `all ${over.length} have`} a custom length.` : `${name} does not change ${over.length} of ${gen.length} scenes: they have a custom length.`,
    action: { label: "Use project length everywhere", onClick: () => p.edit((pr) => { let hit = false; for (const s of pr.scenes) if (!isVideoClip(s) && s.frames_mode === "custom") { s.frames_mode = "project"; hit = true; } return hit; }) } })];
}

/** Swaps width and height in one undo step: portrait from landscape and back. Only when the pipeline gives both a number. */
function flip(p, size) {
  const w = size.find((x) => /width/i.test(x.key)), h = size.find((x) => /height/i.test(x.key));
  if (!w || !h) return null;
  return c.field.default({ label: "Turn the picture", hint: `Swaps width and height: ${h.now} × ${w.now}.`, control: c.button.sm({ label: "⇄ Flip", tone: "ghost", title: "Flip width and height", onClick: () => p.edit((pr) => {
    pr.video = pr.video || {};
    pr.video[w.key] = h.now;
    pr.video[h.key] = w.now;
    return h.now !== w.now;
  }) }) });
}

/** Module settings that belong in Project settings (they declare `home: "project"`), for the modules acting on this pipeline: [[module, name, spec]]. */
const homedSettings = (ps) => !ps || !ps.activeModules ? [] : ps.activeModules().filter((m) => ps.useful(m)).flatMap((m) => Object.entries(m.settings || {}).filter(([, spec]) => spec.home === "project").map(([name, spec]) => [m, name, spec]));
/** The values behind those rows, so the panel redraws when one changes. */
export const homed = (app) => { const ps = app.pipeline, v = ps && ps.currentValues ? ps.currentValues() : {}; return homedSettings(ps).map(([m, name]) => (v[m.id] || {})[name]); };

/** A setting that moves with another one (seconds and frames): the other one's new value, counted at the rate clips are generated at; null when it does not follow. */
export function linked(spec, v, fps) {
  const s = spec.sync, rate = Number(fps) > 0 ? Number(fps) : 25, n = Number(v);
  if (!s || !Number.isFinite(n)) return null;
  return s.per_second ? Math.max(1, Math.round(n * rate)) : Math.max(0.1, Math.round((n / rate) * 100) / 100);
}

/** Continuity's choices, in a card of their own (only while that module acts on the pipeline). */
function frameCarry(app, slots) {
  const ps = app.pipeline;
  if (!ps || !ps.activeModules) return [];
  const values = ps.currentValues();
  const motion = (slots || []).some((s) => s.roles?.some((r) => r.at === "assets.motion_context"));
  const shown = homedSettings(ps)
    .filter(([m, name, spec]) => (motion || m.id !== "continuity" || !["motion", "motion_sound"].includes(name)) && whenSatisfied(values, m.id, spec.when));
  const rowsOf = shown.map(([, name]) => name);
  const rows = shown.map(([m, name, spec]) => {
      const control = m.id === "continuity" && name === "motion_sound" ? { ...spec, under: true, disabled: values.continuity?.motion !== true } : m.id === "continuity" && ["tail_seconds", "tail_frames"].includes(name) ? { ...spec, under: true, disabled: !values.continuity?.tail_video && !values.continuity?.tail_audio } : spec;          // the length in frames is the same setting as the one in seconds
      return settingRow(m.id, name, control, values, (id, n, v) => {
        ps.setModuleValue(id, n, v);
        const other = linked(spec, v, (app.project?.project || {}).frame_rate);
        if (other != null) ps.setModuleValue(id, spec.sync.with, other);
      });
    });
  const carried = values.continuity || {}, on = (...names) => names.some((n) => carried[n] === true && rowsOf.includes(n));
  const what = [on("carry") && "last frame", on("motion") && "motion", on("tail_video") && "video", on("tail_audio") && "sound"].filter(Boolean).join(", ");
  return rows.length ? [fold("project-scenes", "Between scenes", rows, what ? what[0].toUpperCase() + what.slice(1) : "Off")] : [];
}

export function projectRows(p, slots, api, app = {}) {
  const open = p.project;
  if (!open) return [c.emptyState.default({ icon: "folder", title: "No project", hint: "Open or create one." })];
  const free = Boolean(((app.pipeline?.currentValues?.() || {}).full_control || {}).enabled);       // Full control: nothing is put right for the person
  const controls = videoControls(p, slots, free);
  const pick = (...keys) => keys.map((k) => controls.find((x) => x.key === k)).filter(Boolean);
  const frames = pick("num_frames_per_scene")[0] || num(p, "Frames / scene", "num_frames_per_scene", 97);
  const fps = pick("frame_rate")[0] || num(p, "FPS", "frame_rate", 25);
  const size = controls.filter((x) => x !== frames && x !== fps);
  const per = (open.num_frames_per_scene || 97) / (open.frame_rate || 25);
  const negative = (slots || []).some((s) => (s.roles || []).some((r) => r.at === "project.negative"));
  const timed = offersLength(slots);               // a pipeline that holds a picture for a fixed time takes no length or rate
  const words = [p.anchor && "prefix", negative && p.negative && "negative", open.postfix_enabled !== false && p.postfix && "postfix"].filter(Boolean).join(", ");
  return [
    group("Project", c.field.default({ label: "Name", place: "beside", control: c.input.md({ label: "Project name", value: open.name || "", onCommit: (v) => p.rename(v) }) })),
    fold("project-video", "Video", [...(timed ? [frames.field, fps.field] : []), ...size.map((x) => x.field),
      flip(p, size),
      basis(p, slots),
      pictureFit(p, slots),
      ...custom(p, open, frames.label)], [size.map((x) => x.now).join(" × "), timed ? `${per.toFixed(1)} s` : ""].filter(Boolean).join(" · "), true),
    fold("project-prompt", "Prompt", [c.field.default({ label: "Prefix", hint: "Put in front of every scene's prompt.", control: c.textarea.md({ label: "Prefix", value: p.anchor, rows: 2, onInput: (v) => p.setAnchor(v) }) }),
      negative ? c.field.default({ label: "Negative prompt", hint: "What to steer away from.", control: c.textarea.md({ label: "Negative prompt", value: p.negative, rows: 2, onInput: (v) => p.setNegative(v) }) }) : null,
      c.toggle.default({ label: "Postfix", hint: "Appended to every scene (a style or quality tag, say).", checked: open.postfix_enabled !== false, onChange: (v) => p.setField("postfix_enabled", v) }),
      c.field.default({ under: true, label: "Postfix text", control: c.textarea.md({ label: "Postfix", value: p.postfix, rows: 2, disabled: open.postfix_enabled === false, onInput: (v) => p.setPostfix(v) }) }),
      c.toggle.default({ label: "Number shots", hint: "Replaces \"sh\" in global prompt with \"[Shot N]\", increasing N automatically with each \"sh\" in the prompt.", checked: (((p.project || {}).editor_settings || {}).shot_numbers === true), onChange: (v) => p.setPref && p.setPref("shot_numbers", v) })], words ? words[0].toUpperCase() + words.slice(1) : "Empty"),
    ...frameCarry(app, slots),
    ...projectVideoInput(p, sizeOf(open, slots, [0, 0])),
    fold("project-export", "Final render size", [c.field.default({ label: "Size taken from", place: "below", hint: "The size of the exported video: the first clip's, the project's, or any rendered clip's own.", control: c.select.md({ label: "Final render size", options: sizes(open, slots), value: open.export_size_from || "",
      onChange: (v) => p.setField("export_size_from", v) }) })], open.export_size_from === "project" ? "The project's" : open.export_size_from ? "A clip's" : "First clip's"),
    fold("project-split", "Split preview", [c.hint.default({ text: "The prompt each shot is generated with." }), splitPreview(p, api)]),
  ];
}
