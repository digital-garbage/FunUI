// The Scene tab: this clip's prompt, where it starts from, how long it runs.
import { fold } from "./fold.js";
import { composer as c } from "../../composer/composer.js";
import { namesOf, pick } from "./mediapick.js";
import { effFrames, effFps, genUnitId, MAX_GUIDES, isSubclip, isVideoClip, ownerOf, seconds, snapFrames } from "../../shell/scenes.js";
import { gridOf, makesPictures, modelRate, takesReferences } from "../../shell/frame_grid.js";
import { restoreToPlan, withGuides } from "../../shell/edits.js";
import { kinds } from "../../shell/bin.js";
import { sceneReferences } from "../../shell/reference_wiring.js";

const hasRole = (slots, at) => (slots || []).some((s) => (s.roles || []).some((r) => r.at === at));

const MODES = [{ value: "project", label: "Project default" }, { value: "timeline", label: "Timeline trim" }, { value: "custom", label: "Custom" }];

const FITS = [{ value: "crop", label: "Fill (crop)" }, { value: "pad", label: "Fit (black bars)" }, { value: "stretch", label: "Stretch" }];
/** The pipeline step that says how a first or last frame is brought to the clip's shape, or undefined when the model takes neither. */
export const fitSlot = (slots) => (["assets.first_frame", "assets.last_frame"].some((at) => hasRole(slots, at))
  ? (slots || []).find((s) => (s.roles || []).some((r) => r.at === "assets.source_image") && (s.inputs || {}).fit !== undefined) : undefined);
const KEEPS = [{ value: "center", label: "Center" }, { value: "top", label: "Top" }, { value: "bottom", label: "Bottom" }, { value: "left", label: "Left" }, { value: "right", label: "Right" }];
const alignField = (app, slot) => c.field.default({ under: true, label: "Crop keeps", hint: "Which part of the frame stays when its edges are cut off.",
  control: c.select.md({ label: "Crop keeps", options: KEEPS, value: slot.inputs.align || "center", onChange: (v) => app.pipeline.save({ inputs: { [slot.id]: { align: v } } }) }) });
const fitField = (app, slot) => c.field.default({ label: "Frame shape", hint: "What happens to a first, last or guide frame whose shape is not the clip's. Fill cuts the edges off, Fit keeps the whole picture between black bars, Stretch distorts it. One choice for all scenes.",
  control: c.select.md({ label: "Frame shape", options: FITS, value: slot.inputs.fit, onChange: (v) => app.pipeline.save({ inputs: { [slot.id]: { fit: v } } }) }) });

/** A field that holds media from the bin: what is chosen, Select to change it, and an optional clear control. */
const mediaField = (app, p, sc, { label, hint, key, multiple, kinds, empty, clear = false, pinned = [] }) => {
  const ids = (multiple ? sc[key] || [] : sc[key] ? [sc[key]] : []).filter((id) => !pinned.includes(id));
  const set = (next) => p.setScene(sc.id, key, multiple ? next : next[0] || null);
  const names = namesOf([...pinned, ...ids], app.api, () => app.say("bin")).map((name, i) => (i < pinned.length ? `${name} (pinned)` : name));       // a pinned one is sent with every scene
  const full = names.length ? names.join(", ") : empty, shownNames = c.text.sm({ text: full });
  shownNames.node.title = full;
  return c.field.default({ label, hint, control: c.toolbar.default({
    items: [shownNames],
    trailing: [
      c.button.sm({ label: "Select", tone: "ghost", onClick: async () => { const got = await pick(app.api, { title: label, kinds, multiple, current: ids }); if (got) set(got); } }),
      clear ? c.iconButton.sm({ icon: "close", label: `Clear ${label.toLowerCase()}`, title: ids.length ? undefined : pinned.length ? "Pinned for every scene: unpin it by a right-click in the media bin." : "Nothing is chosen here.", disabled: !ids.length, onClick: () => set([]) }) : null,
    ].filter(Boolean) }) });
};

/** The pictures a clip passes through, each with its moment and strength. `length`: the seconds the model will make. */
const guideFields = (app, p, sc, length) => {
  const guides = sc.guide_frames || [], set = (next) => p.setScene(sc.id, "guide_frames", next);
  const change = (i, key, v) => set(guides.map((g, j) => (j === i ? { ...g, [key]: v } : g)));
  const labels = namesOf(guides.map((g) => g.media), app.api, () => app.say("bin"));
  const last = Math.floor(length * 10) / 10, full = guides.length >= MAX_GUIDES;
  const add = async () => {
    const got = await pick(app.api, { title: "Add guide frames", kinds: ["image"], multiple: true, hint: `They are spread evenly over the clip. Set each one's time afterwards. A clip takes up to ${MAX_GUIDES}.` });
    if (got && got.length) set(withGuides(guides, got, length));
  };
  return [
    c.field.default({ label: "Guide frames", hint: "Pictures the clip passes through on its way, each at its own time. The model makes the movement between them.",
      control: c.toolbar.default({ items: [c.text.sm({ text: guides.length ? `${guides.length} set` : "none" })],
        trailing: [c.button.sm({ label: "Add", tone: "ghost", disabled: full, title: full ? `A clip takes up to ${MAX_GUIDES} guide frames.` : undefined, onClick: add })] }) }),
    ...guides.flatMap((g, i) => {
      const n = i + 1, name = c.text.sm({ text: labels[i] });
      name.node.title = labels[i];
      return [
        c.field.default({ under: true, label: `Guide frame ${n}`, control: c.toolbar.default({ items: [name], trailing: [
          c.button.sm({ label: "Select", tone: "ghost", onClick: async () => { const got = await pick(app.api, { title: `Guide frame ${n}`, kinds: ["image"], current: [g.media] }); if (got && got[0]) change(i, "media", got[0]); } }),
          c.iconButton.sm({ icon: "close", label: `Remove guide frame ${n}`, onClick: () => set(guides.filter((_, j) => j !== i)) })] }) }),
        c.field.default({ under: true, label: "Time", hint: g.at > length ? `Past the end of this ${length.toFixed(1)} s clip: this picture is not used.` : "When the clip shows this picture, in seconds from its start.",
          control: c.number.md({ label: `Time of guide frame ${n}`, min: 0, max: Math.max(last, g.at), step: 0.1, precision: 1, value: g.at, onChange: (v) => change(i, "at", v) }) }),
        c.field.default({ under: true, label: "Strength", hint: "1 shows the picture as it is. Lower lets the clip stray from it; very low can add noise to the sound.",
          control: c.number.md({ label: `Strength of guide frame ${n}`, min: 0.05, max: 1, step: 0.05, precision: 2, value: g.strength, onChange: (v) => change(i, "strength", v) }) }),
      ];
    }),
  ];
};

/** A number-or-mode pair: "Project default / Custom", and the number only when Custom. "Timeline trim" stands there once an edge was pulled on the timeline. */
const lengthField = (p, sc, label, hint, modeKey, valueKey, shown, grid) => {
  const trims = modeKey === "frames_mode", mode = !trims && sc[modeKey] === "timeline" ? "custom" : sc[modeKey] || "project";       // the timeline sets lengths, never a rate
  return [c.field.default({ label, hint, control: c.select.md({ label, options: MODES.filter((m) => m.value !== "timeline" || mode === "timeline"), value: mode, onChange: (v) => p.setScene(sc.id, modeKey, v) }) }),
    mode === "custom" ? c.field.default({ under: true, label: `${label} of this scene`, control: c.number.md({ label: `${label} (custom)`, min: grid ? grid.step + grid.base : 1, max: 16384, step: grid ? grid.step : 1, precision: 0, value: sc[valueKey] ?? shown,
      snap: grid ? (v) => snapFrames(v, "round", grid) : undefined, onChange: (v) => p.setScene(sc.id, valueKey, v) }) }) : null];
};

/** "Rendered ≈ Xs · plan Ys - Regenerate to apply" when the render was made at another length than the plan now says. */
function drift(sc, open, rate) {
  const made = ((open.scene_renders || {})[sc.id] || {}).durationSec != null && (sc.frames_mode || "project") === "project" ? rate : null;       // a finished clip plays at the model's own rate
  const plan = effFrames(sc, open) / (made || effFps(sc, open)), shown = seconds(sc, open);
  return c.hint.default({ text: Math.abs(shown - plan) > 0.05 ? `Rendered ≈ ${shown.toFixed(2)}s · plan ${plan.toFixed(2)}s - Regenerate to apply` : `Duration ≈ ${plan.toFixed(2)}s · trim on the timeline` });
}

/** What a video from the bin shows: which file it is. It has no prompt, pictures or length of its own to set. */
const videoRows = (p, app, sc) => [
  group("Video clip", c.field.default({ label: "File", hint: "It plays as it is: Generate skips it. Trim it by its edges on the timeline.",
    control: c.text.sm({ text: sc.source.media_ref ? namesOf([sc.source.media_ref], app.api, () => app.say("bin"))[0] : "(no file)" }) }),
    c.hint.default({ text: `Plays ${seconds(sc, p.project).toFixed(2)} s` })),
  group("", c.checkboxRow.default({ label: "Exclude from the render", hint: "Render leaves this clip out.", checked: Boolean(sc.excluded), onChange: (v) => p.setScene(sc.id, "excluded", v) })),
];

/** A group of fields on one inset card, with its title above when it has one. */
export const card = (...children) => c.inset.group({ rows: children.flat().filter(Boolean) });
export const group = (label, ...children) => c.inset.group({ label, rows: children.flat().filter(Boolean) });

/** What happens when a scene has a first or last frame AND reference pictures: said where both are chosen. */
function bothSet(slots, own, open) {
  const frames = [["first_frame", "First frame"], ["last_frame", "Last frame"]].filter(([key]) => own[key] && hasRole(slots, `assets.${key}`)).map(([, name]) => name);
  if (!frames.length || !takesReferences(slots) || makesPictures(slots) || !sceneReferences(own, open.fixed_references).ids.some((id) => (kinds.get(id) || "image") === "image")) return null;
  return c.banner.info({ text: `References go before the ${frames.join(" and ")}: the prompt enhancer is shown only the references, and <Picture 1> in the prompt is the first reference. The video model gets both, so the clip still ${own.first_frame ? "starts" : "ends"} on your picture.` });
}

export function sceneRows(p, app) {
  const sc = p.selected, open = p.project, own = sc && ownerOf(open, sc), slots = app.pipeline && (app.pipeline.view || app.pipeline.slots)();
  if (!sc) return [c.emptyState.default({ icon: "film", title: "No scene", hint: "Add one on the timeline." })];
  if (isVideoClip(sc)) return videoRows(p, app, sc);
  const cuts = p.scenes.filter((s) => genUnitId(s) === genUnitId(sc)).length > 1;
  const pinned = Object.keys(open.fixed_references || {}), refs = sceneReferences(own, open.fixed_references).ids, set = [own.source_image, own.first_frame, own.last_frame].filter(Boolean).length + (hasRole(slots, "assets.guide_1") ? (own.guide_frames || []).length : 0) + refs.length;
  return [
    ...(sc.removed_from_plan ? [c.banner.info({ text: "Removed from plan - its generated clip stays on the timeline.", action: { label: "Restore to plan", onClick: () => p.edit((pr) => restoreToPlan(pr, sc.id)) } })] : []),
    ...(cuts ? [c.hint.default({ text: "This scene is split into parts. Generate makes the whole scene again, and every part shows its piece of the new video." })] : []),
    ...(isSubclip(sc) ? [c.hint.default({ text: "This is a cut: its prompt is the first part's. Pictures picked here are for the whole uncut scene." })] : [group("Prompt",
      c.textarea.md({ label: "Prompt", value: sc.text || "", rows: 4, onInput: (v) => p.setText(sc.id, v) }),
      c.toggle.default({ label: "Own prefix", hint: "Put this text in front of this scene's prompt instead of the project's prefix. Empty: no prefix for this scene.", checked: typeof sc.anchor === "string", onChange: (v) => p.setScene(sc.id, "anchor", v ? (open.anchor || "") : null) }),
      c.field.default({ under: true, label: "Prefix of this scene", control: c.textarea.md({ label: "Prefix of this scene", value: typeof sc.anchor === "string" ? sc.anchor : open.anchor || "", disabled: typeof sc.anchor !== "string", rows: 2, onInput: (v) => p.setScene(sc.id, "anchor", v) }) }))]),
    fold("scene-pictures", "Pictures", [mediaField(app, p, own, { label: "Aspect ratio source", hint: "The scene's picture. Its shape sets the aspect ratio; the project's Width and Height set the size.",
      key: "source_image", multiple: false, kinds: ["image", "video"], empty: "none", clear: true }),
    ...(hasRole(slots, "assets.first_frame") ? [mediaField(app, p, own, { label: "First frame", hint: makesPictures(slots) ? "The picture to edit: the prompt says what changes in it. Empty: made from the prompt alone." : "The clip starts with this picture (image to video). Empty: made from the prompt alone.",
      key: "first_frame", multiple: false, kinds: ["image"], empty: "none", clear: true })] : []),
    ...(hasRole(slots, "assets.last_frame") ? [mediaField(app, p, own, { label: "Last frame", hint: "The clip ends on this picture. Empty: the end is free.",
      key: "last_frame", multiple: false, kinds: ["image"], empty: "none", clear: true })] : []),
    ...(hasRole(slots, "assets.guide_1") ? guideFields(app, p, own, effFrames(own, open) / (modelRate(slots) || effFps(own, open))) : []),
    ...(fitSlot(slots) ? [fitField(app, fitSlot(slots)), fitSlot(slots).inputs.fit === "crop" ? alignField(app, fitSlot(slots)) : null].filter(Boolean) : []),
    ...(takesReferences(slots) || refs.length ? [mediaField(app, p, own, { label: "References", hint: "Pictures, videos and sounds the model takes looks, people or a voice from. In the prompt, <Picture 1> is the first picture, <Picture 2> the second. How many are used depends on the model.", key: "references", multiple: true, kinds: ["image", "video", "audio"], empty: "none", clear: true, pinned })] : []), bothSet(slots, own, open)],
      set ? `${set} set` : "none", true),
    fold("scene-length", "Length", [lengthField(p, sc, "Frames", `${makesPictures(slots) ? "How long the picture stays on the timeline" : "How long this scene is"}, in frames. Project default: the length in Project settings. Custom: a length of its own.`, "frames_mode", "frames", effFrames(sc, open), gridOf(slots)),
      lengthField(p, sc, "FPS", makesPictures(slots) ? "Frames per second of this scene. The same frames at a higher number keep the picture on the timeline for a shorter time." : "Frames per second of this scene. The same frames at a higher number play shorter.", "fps_mode", "fps", effFps(sc, open)),
      drift(sc, open, modelRate(slots))], `${seconds(sc, open).toFixed(1)} s`),
    group("", c.checkboxRow.default({ label: "Exclude from full generation", hint: "Generate and Render leave this scene out.", checked: Boolean(sc.excluded), onChange: (v) => p.setScene(sc.id, "excluded", v) })),
  ];
}
