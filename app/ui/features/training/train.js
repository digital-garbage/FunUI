// Step 3, Train: the settings, Start and Stop. The graph, previews and progress of a run are in the Results step.
import { composer as c } from "../../composer/composer.js";
import { stillOf } from "./state.js";

/** The node's own defaults. A set remembers what was changed from them. */
export const DEFAULTS = {
  name: "funui_lora", use: "all", preview_every: 0, preview_strength: 1, save_every: 0, steps: 500, learning_rate: 0.0001, rank: 16, algorithm: "LoRA", optimizer: "AdamW", loss: "MSE",
  grad_accumulation: 1, resolution: 512, frames: 33, fps: 0, start: "start", seed: 0,
  lora_dtype: "bf16", gradient_checkpointing: true, swap_blocks: 0,
};
const opts = (list) => list.map((v) => ({ value: v, label: v }));

/** The settings for a run: the defaults, then what the set remembers. */
export const settingsOf = (doc) => ({ ...DEFAULTS, ...((doc && doc.settings) || {}), use: "all" });      // the Data step decides what is in; a set made before that remembers an old choice

const fmt = (n) => (Number.isFinite(n) ? (Math.abs(n) >= 0.01 ? n.toFixed(4) : n.toPrecision(3)) : "");
const clock = (s) => { s = Math.round(s || 0); return s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`; };
const seconds = (s) => (s >= 10 ? `${Math.round(s)} s` : `${s.toFixed(1)} s`);
export { fmt, clock, seconds };

/** Seconds each step took, as a line. A step that also loaded the model (the first after a start or a restart) has no number and is bridged. */
export function stepTimes(times) {
  const real = (times || []).filter((t) => t !== null && t !== undefined);
  if (real.length < 2) return null;
  let last = real[0];
  const values = times.map((t) => { if (t !== null && t !== undefined) last = t; return last; });
  return c.chart.line({ series: [{ name: "seconds per step", values, tone: "good" }], xLabel: "step", yLabel: "seconds", height: "sm", empty: "" });
}

export function trainStep({ app, session, go, ui }) {
  const doc = session.doc, live = c.region.stack({ gap: "md", children: [notice(ui, go)].filter(Boolean) });      // redrawn on its own while a run goes on: the settings stay as they are
  ui.monitorBox = live;
  live.node.hidden = !notice(ui, go);          // nothing to say yet: no gap for it either
  ui.controls = () => footControls(ui, ((session.doc || {}).items || []).length);          // shown in the window's footer, with the run's state beside them, whatever set is open
  if (!doc) return c.region.stack({ gap: "lg", children: [live, c.emptyState.default({ title: "No set open", hint: "Pick or make a training set in the Data step.", action: c.button.sm({ label: "Back to data", tone: "primary", onClick: () => go("data") }) })] });
  const v = settingsOf(doc);
  const set = (key) => (value) => { session.edit((d) => { d.settings = { ...(d.settings || {}), [key]: value }; }); };
  const num = (key, label, hint, { under, ...o } = {}) => c.field.default({ label, hint, under, control: c.number.md({ label, value: v[key], onChange: set(key), ...(Number.isInteger(o.step) ? { precision: 0 } : {}), ...o }) });      // steps of a whole number: the setting takes whole numbers only
  const pickOf = (key, label, hint, options) => c.field.default({ label, hint, control: c.select.md({ label, options, value: v[key], onChange: set(key) }) });
  const flag = (key, label, hint) => c.toggle.default({ label, hint, checked: v[key], onChange: set(key) });

  const items = doc.items;
  const used = items;
  const slots = (app.pipeline && app.pipeline.slots && app.pipeline.slots()) || [];
  const hasAudioVae = slots.some((s) => s.id === "audio_vae");
  const caption = used.filter((i) => i.caption.trim()).length;

  const name = c.field.default({ label: "Name of the LoRA", hint: "Saved in your loras folder. An earlier file is never overwritten.", control: c.input.md({ label: "Name", value: v.name, onCommit: set("name") }) });

  const advanced = c.collapsible.default({ label: "More settings", open: ui.advanced, onToggle: (o) => { ui.advanced = o; }, body: c.region.stack({ gap: "sm", children: [
    pickOf("algorithm", "Adapter", "LoRA is the common one.", opts(["LoRA", "LoHa", "LoKr", "OFT"])),
    pickOf("optimizer", "Optimizer", "How the weights are updated.", opts(["AdamW", "Adam", "SGD", "RMSprop"])),
    pickOf("loss", "Loss", "How the error is measured.", opts(["MSE", "L1", "Huber", "SmoothL1"])),
    num("grad_accumulation", "Gradient accumulation", "Steps added up before the weights change: a bigger batch for less memory.", { min: 1, max: 256, step: 1 }),
    pickOf("lora_dtype", "LoRA precision", "How the file is stored.", opts(["bf16", "fp32"])),
    num("seed", "Seed", "The same seed repeats the same run.", { min: 0, max: Number.MAX_SAFE_INTEGER, step: 1 }),
    flag("gradient_checkpointing", "Save memory (gradient checkpointing)", "Slower, but needs far less memory."),
    num("swap_blocks", "Blocks kept in system memory", "Block swap: this many transformer blocks wait in system memory and come to the card one layer at a time. Slower; each block frees about 0.75 GiB (H3 has 50). 0 keeps the whole model on the card.", { min: 0, max: 128, step: 1 }),
  ] }) });

  return c.region.stack({ gap: "lg", children: [
    live,
    c.hint.default({ text: used.length ? `${used.length} item${used.length > 1 ? "s" : ""} will be learned from (${caption} with tags). ${used.length - caption ? "Items without a caption are learned from with only the prefix and postfix." : ""}`.trim()
      : `"${session.name}" is empty. Add media in the Data step.` }),
    hasAudioVae ? c.banner.info({ text: "Trains picture and sound together, one clip at a time: slow, and needs a lot of memory. Start with learning rate 0.0001 and rank 16. A turbo model can lose its few-step quality." }) : null,
    c.group.default({ label: "Basics", rows: [name,
      num("steps", "Steps", "More steps learn more and can overdo it.", { min: 1, max: 100000, step: 10 }),
      num("learning_rate", "Learning rate", "How big each step is. Lower is safer and slower.", { min: 0.0000001, max: 1, step: 0.0001, precision: 7 }),
      num("rank", "Rank", "How much it can learn. Higher holds more detail and makes a bigger file.", { min: 1, max: 128, step: 1 }),
      num("save_every", "Save a copy every (steps)", "0 saves only the finished LoRA. Otherwise a copy of the LoRA so far goes to your loras folder every this many steps, named like yourname_step200, so you can pick the best moment. A training that is cut off, for example by a power loss, can be carried on from the last copy.", { min: 0, max: 100000, step: 10 }),
      num("preview_every", "Preview every (steps)", "0 never. Otherwise training waits every this many steps while your pipeline makes a picture or clip with the LoRA so far (the picked scene, the project's own settings), then carries on. Needs the LoRA module in the pipeline; each wait loads the models again. This browser tab makes the previews, so keep it open.", { min: 0, max: 100000, step: 10 }),
      num("preview_strength", "Preview strength", "How strongly the LoRA is applied in previews. 1 is the usual; use a negative value (for example -1) to see a LoRA trained to be subtracted. Only for previews: it is not part of the training.", { under: true, min: -10, max: 10, step: 0.1, precision: 2 })] }),
    c.group.default({ label: "Pictures and clips", rows: [
      num("resolution", "Size", "Pixels per side. Everything is fitted to about this area, and cut to one shape: the middle one between the tallest and the widest of the set.", { min: 64, max: 2048, step: 32, snap: (n) => Math.round(n / 32) * 32 }),
      num("frames", "Frames per clip", "For video models. H3 rounds to its own grid (17 x n + 5).", { min: 1, max: 1025, step: 1 }),
      num("fps", "Frames per second", "0 uses each clip's own rate (H3: 24).", { min: 0, max: 120, step: 0.5 }),
      pickOf("start", "Take frames from", "Which part of a clip longer than that is used, picture and sound.", [{ value: "start", label: "The start of the clip" }, { value: "middle", label: "The middle" }])] }),
    advanced,
  ].filter(Boolean) });
}

/** The footer's controls. Each keeps its place and its width whatever the run does: what cannot be used now is greyed. Drawn again only when one of them changes. */
function footControls(ui, items) {
  const run = ui.run, waiting = run.state === "paused" || run.state === "previewing", busy = run.active || run.state === "previewing";       // waiting: between steps nothing is training, the run is still open
  const canPreview = Boolean(run.state === "paused" && run.paused && run.paused.preview), asked = Boolean(ui.holdPause);
  const key = JSON.stringify([run.state, busy, asked, canPreview, items > 0]);
  if (ui.drawnControls && ui.drawnControls.key === key) return ui.drawnControls.list;
  const pause = run.state === "paused" ? c.button.lg({ label: "Resume", minChars: 16, tone: "primary", onClick: () => ui.resume() })
    : c.button.lg({ label: run.state === "previewing" ? "Stay paused" : "Pause", minChars: 16, tone: "neutral", disabled: asked || !["training", "previewing"].includes(run.state),
      title: run.state === "previewing" ? "Wait after this preview instead of carrying on" : asked && run.state === "training" ? "Pausing at the end of this step" : "Wait at the end of a step; Resume carries on from there", onClick: () => ui.pause() });
  ui.drawnControls = { key, list: [
    pause, c.button.lg({ label: "Stop", tone: "danger", disabled: !busy && !waiting, title: "End this training for good. Pause keeps it for later.", onClick: () => ui.stop() }),
    c.button.lg({ label: "Preview now", tone: "neutral", disabled: !canPreview, title: canPreview ? "Make a picture or clip with the LoRA so far" : "Pause the training first: a preview is made with the LoRA so far", onClick: () => ui.previewNow() }),
    c.button.lg({ label: busy ? "Training…" : "Start training", minChars: 18, tone: "primary", busy: Boolean(busy), disabled: busy || waiting || !items, onClick: () => ui.start() })] };
  return ui.drawnControls.list;
}

/** What the controls said last (Pausing, Stopping): shown beside the controls in Train, not with the graph in Results. */
const aboutControls = (message) => /^(Pausing|Stopping|It will wait)/.test(message || "");

/** The run's state in a few words, beside the controls in the footer. */
export function footNote(ui) {
  const run = ui.run;
  if (aboutControls(run.message)) return run.message;
  if (!run.shown) return "";
  return { training: `Training, step ${run.step || 0} of ${run.total || 0}`, queued: "Starting", paused: `Paused at step ${run.step || 0}`, previewing: "Making a preview", done: "Finished", stopped: "Stopped", error: "Stopped with an error" }[run.state] || "";
}

/** What the Train step says about a run: where to look, and the error if it failed. */
export function notice(ui, go) {
  const run = ui.run;
  if (!run.shown) return null;
  const where = c.toolbar.default({ items: [c.button.sm({ label: "Open Results", tone: "ghost", onClick: () => go("results") })] });
  if (run.error) return c.region.stack({ gap: "md", children: [c.inlineError.default({ text: run.error }), where] });
  const text = { done: "Training finished.", stopped: "Training stopped.", paused: `Training paused at step ${run.step || 0}.`, previewing: "Making a preview.", queued: `${(run.message || "Starting").replace(/\.$/, "")}.` }[run.state] || "Training started.";
  return c.region.stack({ gap: "md", children: [c.banner.info({ text: `${aboutControls(run.message) ? `${run.message}. ` : ""}${text} Graphs and previews are on the Results step.` }), where] });
}

/** Progress, the message, and the loss graph. */
export function monitor(ui) {
  const run = ui.run;
  if (!run.shown) return null;
  const chart = c.chart.line({ series: [{ name: "loss", values: run.loss, tone: "accent" }, ...(run.smooth.length > 1 ? [{ name: "smoothed", values: run.smooth, tone: "good" }] : [])],
    xLabel: "step", yLabel: "loss", height: "md", empty: ["error", "stopped", "done"].includes(run.state) ? "No steps were made" : "The first steps are on their way" });
  const done = run.step || 0, total = run.total || 1;
  const left = run.stepSeconds && run.state === "training" ? run.stepSeconds * (total - done) : 0;
  const lines = [
    run.state === "training" || run.state === "queued" ? `Step ${done} of ${total}` : null,
    run.stepSeconds ? `${seconds(run.stepSeconds)} per step on average${run.lastStep ? `, ${seconds(run.lastStep)} for the last` : ""}` : null,
    run.elapsed ? `${clock(run.elapsed)} spent in all, the restarts included` : null,
    left ? `about ${clock(left)} left` : null,
    run.message && !aboutControls(run.message) ? run.message : null,
  ].filter(Boolean);
  const stepChart = stepTimes(run.times);
  const previews = ui.previews && ui.previews.length ? c.gallery.adaptive({ id: "training-previews", cols: 3, selection: [],
    items: ui.previews.map((p) => ({ id: p.id, label: `Step ${p.step}`, thumb: stillOf(p), badge: p.media_kind })),
    onActivate: (item) => ui.peek(ui.previews.find((p) => p.id === item.id)) }) : null;
  const heading = { done: "Finished", error: "Stopped with an error", stopped: "Stopped", paused: `Paused at step ${done}`, previewing: `Making a preview at step ${done}` }[run.state] || "Training";
  return c.group.default({ label: heading, rows: [c.region.stack({ gap: "lg", children: [
    run.state === "previewing" ? c.progress.indeterminate({ label: "Making a preview" }) : null,
    run.state === "training" ? c.progress.bar({ value: done, max: total, label: "Training progress" }) : run.state === "queued" ? c.progress.indeterminate({ label: "Waiting for the backend" }) : null,
    lines.length ? c.hint.default({ text: lines.join(" · ") }) : null,
    run.error ? c.inlineError.default({ text: run.error }) : null,
    run.lora ? c.banner.info({ text: `Saved as ${run.lora}. Pick it in the LoRA module of Models & Pipeline to try it.` }) : null,
    previews,
    chart,
    stepChart,
    run.loss.length ? c.hint.default({ text: `Latest loss ${fmt(run.loss[run.loss.length - 1])}. It should fall at first, then wobble; a LoRA is rarely better after the wobble stops shrinking.` }) : null,
  ].filter(Boolean) })] });
}
