// The "Video input" card: how a picked reference video is got ready (size, crop, rate, skip, cut, every Nth, cap).
import { composer as c } from "../../composer/composer.js";
import { fold } from "./fold.js";
import { BLANK, FITS, RATES } from "../../shell/video_input.js";

/** `use`: the settings shown, greyed while the card is off; `save(next)` stores them. `size`: the project's width/height, offered as a one-tap target. */
function settingsCard(use, save, size) {
  const set = (key) => (v) => save({ ...use, [key]: v });
  const disabled = !use.on;
  const n = (label, key, { min = 0, max = 100000, hint, step = 1, under } = {}) => c.field.default({ label, hint, under, control: c.number.md({ label, min, max, step, precision: 0, value: use[key], disabled, onChange: set(key) }) });
  return [
    c.toggle.default({ label: "Prepare video inputs", hint: "Size, crop, frame rate and which frames a picked reference video gives the model. Off: the video loads whole. The model reads the result at 24 FPS.", checked: use.on, onChange: set("on") }),
    c.label.section({ text: "Frames" }),
    n("Skip first", "skip_first", { hint: "Frames dropped from the start." }), n("Cut last", "cut_last", { hint: "Frames dropped from the end." }),
    n("Every Nth frame", "every_nth", { min: 1, max: 1000, hint: "1 keeps every frame." }), n("Frame cap", "frame_cap", { hint: "0 = no limit." }),
    c.field.default({ label: "Frame rate", hint: "Skip, cut, every Nth and the cap count frames at this rate. A low rate repeats frames, so motion looks stepped; length and sound stay.",
      control: c.select.md({ label: "Frame rate", options: RATES, value: use.fps_from, disabled, onChange: set("fps_from") }) }),
    use.fps_from === "custom" ? n("FPS", "fps", { min: 1, max: 1000, under: true }) : null,
    c.label.section({ text: "Picture" }),
    n("Width", "width", { max: 16384, hint: "0 keeps the video's own." }), n("Height", "height", { max: 16384, hint: "0 keeps the video's own." }),
    c.field.default({ label: "Turn the picture", hint: "Swaps width and height.", control: c.button.sm({ label: "⇄ Flip", tone: "ghost", title: "Flip width and height", disabled, onClick: () => save({ ...use, width: use.height, height: use.width }) }) }),
    size ? c.button.sm({ label: `Use the project's size (${size[0]}×${size[1]})`, tone: "ghost", disabled, onClick: () => save({ ...use, width: size[0], height: size[1] }) }) : null,
    c.field.default({ label: "When the shape differs", control: c.select.md({ label: "When the shape differs", options: FITS, value: use.fit, disabled, onChange: set("fit") }) }),
    n("Round to a multiple of", "multiple_of", { min: 1, max: 256, hint: "Width and height are rounded down to it. Most models want 32." }),
    c.label.section({ text: "Crop the edges first (%)" }),
    n("Left", "crop_left", { max: 90 }), n("Right", "crop_right", { max: 90 }), n("Top", "crop_top", { max: 90 }), n("Bottom", "crop_bottom", { max: 90 }),
  ];
}

/** `size`: the size the project's clips are made at, [0, 0] when unknown. */
export function projectVideoInput(p, size = [0, 0]) {
  const open = p.project, use = { ...BLANK, ...(open.video_input || {}) };
  return [fold("project-video-input", "Video input", settingsCard(use, (next) => p.setField("video_input", next), size[0] && size[1] ? size : null), use.on ? "On" : "Off")];
}
