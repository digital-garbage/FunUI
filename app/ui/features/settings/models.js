// Models & Pipeline: every node in the live pipeline by group, its values editable, and its shape: swap, add, remove, rewire, regroup.
// The server refuses what would not build (a type that does not fit, a loop) and says why; the reason is shown and nothing changes.
import { composer as c } from "../../composer/composer.js";
import { moduleRows } from "./modulelist.js";
import { plainly } from "../../shell/plainly.js";
import { DRIVEN } from "../../shell/scenes.js";
import { familyOf } from "../../shell/frame_grid.js";
import { seedMode, stepsNote } from "./field.js";
import { labelOf, showing, shownValues, sourcesFor, waiting as greyed } from "./wiring.js";

const SEP = "\0", NEW_GROUP = "\0new";
const fed = (v) => Array.isArray(v);
export const plain = (n) => { const t = String(n).replace(/_/g, " ").replace(/\b(lora|sla|vae|gguf|fp8|int8)\b/gi, (w) => ({ lora: "LoRA", sla: "SLA", vae: "VAE", gguf: "GGUF", fp8: "FP8", int8: "INT8" })[w.toLowerCase()]); return t.charAt(0).toUpperCase() + t.slice(1); };          // a widget with no label of its own reads as words, not as its code name

export const widgetControl = (w, current, set) => {
  const label = w.name, disabled = Boolean(w.disabled);
  if (w.type === "COMBO") {
    const choices = [...(w.choices || [])], unset = current == null || current === "";
    if (!unset && !choices.includes(current)) choices.unshift(current);       // a file gone from disk still shows, so saving something else cannot swap it out
    // Nothing chosen shows as nothing chosen: showing the first file would look picked while the run has none
    // (and with one file there is nothing to change to, so it could never be picked).
    // A list that holds "" offers it as a choice of its own ("no file here", an optional slot): picking it clears the slot.
    const blank = choices.includes("");
    const options = [...(unset && !blank ? [{ value: "", label: " -  choose  - " }] : []), ...choices.map((v) => ({ value: v, label: v === "" ? " -  none  - " : (w.labels && w.labels[String(v)]) || String(v) }))];
    return choices.length ? c.select.md({ label, disabled, value: unset ? "" : current, options, onChange: (v) => { if (v !== "" || blank) set(choices.find((x) => String(x) === String(v)) ?? v); } })       // the choice itself: a select gives back text, and the engine needs 8, not "8"
      : c.hint.default({ text: "No choices available - nothing found in the models folder." });
  }
  if (w.type === "INT" || w.type === "FLOAT") {
    return c.number.md({ label, disabled, value: current ?? w.default ?? 0, min: w.min, max: w.max, step: w.step ?? (w.type === "INT" ? 1 : undefined),
      precision: w.type === "INT" ? 0 : undefined, onChange: set });
  }
  return w.multiline ? c.textarea.md({ label, disabled, value: current ?? "", rows: 4, onCommit: set }) : c.input.md({ label, disabled, value: current ?? "", onCommit: set });
};

const FILE = /\.(safetensors|sft|gguf|ckpt|pt|pth|bin|onnx)$/i;
/** Whether a step asks something of the person: a model file to pick, the sampler, or a problem. The rest is plumbing
 *  features need wired in, shown only under "Show all steps" (v4 kept it inside a fixed graph). */
const NO_FILES = (slot, w) => w.type === "COMBO" && Array.isArray(w.choices) && !w.choices.length && !(slot.inputs || {})[w.name];          // a file to pick, and none found yet
const FOLDER = { denoiser: "diffusion_models", text_encoder: "text_encoders", video_vae: "vae", audio_vae: "vae", vae: "vae", checkpoint: "checkpoints", lora: "loras", veda_predictor: "veda", adapter: "spark" };
const MODULE_FOLDER = { lora: "loras", corrector: "h3_correctors", decode_vae: "vae", streaming: "spark", veda: "veda" };
const folderFor = (slot, w) => FOLDER[w.name] || MODULE_FOLDER[slot.module] || "";
export const needsChoice = (slot, spec, broken) => broken || spec === null || /Loader$/.test(slot.node) || Object.values(spec ? {} : slot.inputs || {}).some((v) => typeof v === "string" && FILE.test(v))
  || Boolean(spec) && ((spec.widgets || []).some((w) => NO_FILES(slot, w)) || (spec.widgets || []).some((w) => w.name === "steps" || w.name === "sampler_name"
    || (w.type === "COMBO" && [...(w.choices || []), (slot.inputs || {})[w.name]].some((v) => typeof v === "string" && FILE.test(v)))));
const ALL_KEY = "funui_models_all";

export const models = (app) => function mount(ctx = {}) {
  const ps = app.pipeline, api = app.api;
  const page = c.region.stack({ gap: "md" });
  let reading = true;             // the forms of the parts were not read yet: nothing to list
  let specs = {}, specsOf = "", note = "", off = null, gone = false, connected = null;          // null: not asked yet
  const unfolded = new Map();          // which groups of fields are open, kept while the window is
  const together = (make, also) => (app.pipelineHistory ? app.pipelineHistory.together(make, also) : make());          // one step for Undo, however many saves it takes
  const slotsNow = () => ps.slots() || [];
  const say = (text) => { note = text; draw(); };
  const label = (slot) => labelOf(slot, specs, slotsNow());

  let again = true;             // the page was just opened: the files each station picks from are asked of the backend once more
  async function describe() {
    const family = familyOf(slotsNow());
    if (family !== specsOf) { specs = {}; specsOf = family; }          // another model: its own forms and files
    const missing = [...new Set(slotsNow().map((s) => s.node))].filter((n) => again || !(n in specs));          // asked again: what is known stays on the page until the answer is here
    const fresh = again;
    if (!missing.length) return;
    again = false;
    let got = null;
    try { got = (await api.describeNodes(missing, fresh, family)).nodes || {}; note = ""; } catch (err) { note = err.message; }
    if (got && family === specsOf) missing.forEach((n) => { specs[n] = got[n] || null; });      // only an answer can say a file is missing; no answer is asked again next time
  }
  const setInput = (slot, name) => (value) => together(() => putInput(slot, name, value));
  async function putInput(slot, name, value) {
    const live = slotsNow().find((x) => x.id === slot.id) || slot;           // the slot as it is now, not as drawn: an answer may have replaced it
    if (live.node !== slot.node) return say(`That setting belonged to a step that was replaced meanwhile: the value was not kept.`);
    if (JSON.stringify((live.inputs || {})[name]) === JSON.stringify(value)) return;          // a blur that changed nothing saves nothing
    await ps.save({ inputs: { [slot.id]: { [name]: value } } });
    if (name === "family") await describe();          // another model: the forms are read again before the page is drawn
    const spec = specs[slot.node];
    if (spec && (spec.widgets || []).some((w) => (w.shows || []).some((c) => c.input === name))) {      // a choice that brings fields: what they show is what runs
      const now = slotsNow().find((x) => x.id === slot.id);
      const fill = now && shownValues(now, spec);
      if (fill && Object.keys(fill).length) await ps.save({ inputs: { [slot.id]: fill } });
    }
    say([...(ps.refused() || []), ...ps.saveNotes()].join(" "));
  }
  // A value the project owns (the size, the length, the resolution basis) is read from and written to the project: Generate
  // sends the project's value, so a copy kept only in the step would show one number and run another.
  const projectOwned = (slot, name) => (slot.roles || []).find((r) => r.input === name && (r.at === "project.video" || r.at === "project.resolution_basis"));
  const projectValue = (slot, name, fallback) => {
    const role = projectOwned(slot, name), p = app.project;
    if (!role || !p || !p.project) return fallback;
    const field = role.at === "project.resolution_basis" ? "resolution_basis" : DRIVEN[role.drives];
    const now = field ? p.project[field] : (p.video || {})[role.input] ?? (p.video || {})[role.was];
    return now === undefined || now === null ? fallback : now;
  };
  const setProjectOwned = (slot, name) => {
    return (value) => {
      const role = projectOwned(slot, name), p = app.project, was = projectValue(slot, name, undefined);
      const put = (v) => {
        if (!role || !p || !p.project) return;
        const field = role.at === "project.resolution_basis" ? "resolution_basis" : DRIVEN[role.drives];
        if (field) p.setField(field, v); else p.setVideo(role.input, v);
      };
      const moved = was !== undefined && JSON.stringify(was) !== JSON.stringify(value);
      return together(() => { put(value); return putInput(slot, name, value); },          // the step keeps its own copy too, so the two never disagree
        moved ? { changes: [{ slot: slot.id, name, was, now: value }], undo: () => put(was) } : null);
    };
  };
  const confirm = (title, message, tone) => c.modal.dialogue({ title, message, tone, confirmLabel: title.split(" ")[0] }).result;

  const attentionRows = () => mods.attention().filter((a) => a.state !== "installed").map((a) => {
    if (a.state === "restart_required") return c.settingsRow.default({ label: a.title, hint: "Available after the backend restarts.",
      control: c.button.sm({ label: "Restart backend…", tone: "primary", onClick: () => app.maintenance.restart().catch((err) => c.toast.warn({ text: err.message })) }),
    });
    const compiling = a.state === "source_required";
    const busy = a.state === "pending";
    const hint = a.failed || (compiling
      ? "No compatible precompiled wheel was found on the backend."
      : busy ? "The backend is preparing this dependency." : "Install this optional dependency on the connected backend.");
    return c.settingsRow.default({ label: a.title, hint,
      control: c.button.sm({ label: busy ? "Installing…" : compiling ? "Compile…" : a.failed ? "Try again" : "Install", tone: "primary", busy: Boolean(busy), disabled: busy,
        onClick: async () => {
          if (compiling && !await c.modal.dialogue({ title: `Compile ${a.title} from source?`,
            message: "This can take a while and needs the CUDA toolkit and a C++ compiler on the backend. The backend checks for a wheel again before building.",
            confirmLabel: "Compile from source" }).result) return;
          try {
            await api.setAddon(a.id, true, compiling ? { compile_source: true, wheel_check: a.wheel_check } : {});
            await mods.load(true);
            draw();
          } catch (err) {
            c.toast.warn({ text: err.message });
          }
        },
      }),
    });
  });

  const visible = () => slotsNow().filter((s) => !s.hidden);          // the settings holder is a slot the menus use, not a station to show

  // A part the backend does not have: said plainly. FunUI runs only its own modules.
  const installRow = () => c.hint.default({ text: "The backend does not have this part. Update FunUI on the backend, or pick another." });

  // The Veda predictors (method veda): the official files that are not in models/veda yet, none at all once both are. The files are not ours to host (MiniMax H3 Community
  // License), so the one way offered is a fetch from the official Hugging Face address on this click, with the licence beside it.
  let vedaSeen = null;          // the last answer: a redrawn page paints it at once, so the row does not empty and fill again
  const vedaRow = () => {
    const row = c.region.stack({ gap: "sm" });
    let timer = null, fetching = false, painted = null;
    const mb = (n) => `${Math.round(n / 1048576)} MB`;
    const paint = (r) => {
      const key = JSON.stringify(r);
      if (key === painted) return;          // nothing changed: leave the rows as they are
      painted = key;
      const busy = r.models.some((m) => m.state === "downloading");
      if (!r.models.some((m) => m.state !== "ready")) return row.set([]);          // both are there: nothing to offer
      row.set([...((r.files || []).length ? [] : [c.banner.info({ text: "Veda needs a predictor file in the backend's models/veda folder. You can fetch it from Hugging Face; nothing downloads until you click." })]),
        ...r.models.filter((m) => m.state !== "ready").map((m) => c.settingsRow.default({ label: `${m.title} · ${mb(m.size)}`, hint: m.state === "error" ? `Failed: ${m.error}` : m.state === "downloading" ? `${Math.floor(100 * m.done / m.size)}%` : m.hint,
          control: c.button.sm({ label: m.state === "downloading" ? "Downloading…" : m.state === "error" ? "Try again" : "Download", tone: "primary", busy: m.state === "downloading", disabled: busy,
            onClick: async () => { try { await api.vedaDownload(m.id); fetching = true; } catch (err) { c.toast.warn({ text: err.message }); } show(); } }) })),
        c.settingsRow.default({ label: `By downloading you accept the ${r.license.name}.`, hint: "FunUI does not host or bundle the file. It has its own terms of use, including who may use it and where.",
          control: c.button.sm({ label: "Read the licence", tone: "ghost", onClick: () => app.dom.openTab(r.license.url) }) })]);
    };
    const show = async () => {
      let r;
      try { r = await api.vedaState(); } catch (err) { return painted ? undefined : row.set([c.hint.default({ text: `Could not ask about the Veda predictor: ${err.message}` })]); }
      if (gone) return;
      vedaSeen = r;
      const busy = r.models.some((m) => m.state === "downloading");
      if (fetching && !busy) { fetching = false; specs = {}; describe().then(draw); }      // a download ended: the predictor list is read again
      paint(r);
      clearTimeout(timer);
      timer = busy ? setTimeout(() => { if (!gone && row.node && row.node.isConnected) show(); }, 1500) : null;      // a redrawn page leaves its old row behind: that one stops asking
    };
    if (vedaSeen) paint(vedaSeen);
    show();
    return row;
  };

  // The one switch of a module that is a step of its own (SLA, Compile): on its page it is the module's switch.
  const ownSwitch = (slot) => {
    const w = ((specs[slot.node] || {}).widgets || []).find((x) => x.name === "enabled" && x.type === "BOOLEAN");
    return w ? { on: Boolean((slot.inputs || {}).enabled ?? w.default), hint: w.tooltip || "", set: setInput(slot, "enabled") } : null;
  };
  const seedOf = (slot) => (slot.roles || []).filter((r) => r.at === "generation.seed").map((r) => r.input);
  const freshSeed = () => { const p = app.project; return Boolean(p && p.project && p.pref) && p.pref("random_seed", true) !== false; };

  const foldsOf = (block) => ((block.folds || []).length ? [c.region.stack({ gap: "sm", children: block.folds })] : []);
  /** Fields that belong together (one LoRA and its values) are a group that opens and closes; closed, it says what is in it. */
  const folded = (slot, title, rows, spec) => {
    const of = (spec.widgets || []).filter((w) => w.group === title), key = `${slot.id}\0${title}`;
    const at = (w) => { const v = (slot.inputs || {})[w.name]; return v === undefined ? w.default : v; };
    const file = of.find((w) => w.file), empty = file && (!at(file) || at(file) === "None");
    if (!unfolded.has(key)) unfolded.set(key, !empty);
    const amount = of.find((w) => w.type === "FLOAT");
    return c.inset.fold({ label: title, open: unfolded.get(key), onToggle: (open) => unfolded.set(key, open), rows,
      summary: !file ? "" : empty ? "None" : [at(file), amount ? at(amount) : null].filter((x) => x != null).join(" · ") });
  };

  // The rows of one step. `bare`: the page around it already says what it is, so nothing is said when it has no fields.
  // -> rows, with the groups that open and close apart in `folds`.
  const slotBlock = (slot, idle = false, bare = false) => {
    const spec = specs[slot.node];
    if (spec === undefined) return [c.hint.busy({ text: "Loading…" })];
    const head = c.header.sm({ text: label(slot) });
    if (spec === null && (ps.skipped && ps.skipped() || {})[slot.id]) return [head, c.banner.warn({ text: `${label(slot)} is skipped because the backend does not have it, so the run goes without it. The Log says why.` })];
    if (spec === null) return [head, c.banner.warn({ text: `${label(slot)} is not on the backend, so this step can't be edited or run. Update FunUI on the backend.` }), installRow(slot.node)];
    // A field that counts only with another module (the stage a LoRA works in belongs to Two stages) is left out when that module is absent, and greyed out while it is off.
    const partner = (w, state) => (w.needs_module || []).some((id) => ps.moduleState && ps.moduleState(id) === state);
    const gone = new Set((spec.widgets || []).filter((w) => partner(w, "absent")).map((w) => w.name));
    const seeds = seedOf(slot), hidden = new Set([...(slot.module && ownSwitch(slot) ? ["enabled"] : []), ...(freshSeed() ? seeds : [])]);
    const fields = (spec.widgets || []).filter((w) => !gone.has(w.name) && !hidden.has(w.name) && !(w.shows || []).some((x) => gone.has(x.input)) && (showing(w, slot, spec) || greyed(w, slot, spec)));
    const drawn = (list) => list.flatMap((w) => {
      const disabled = idle || !showing(w, slot, spec) || partner(w, "off");
      const cur = slot.inputs && slot.inputs[w.name];
      const value = projectValue(slot, w.name, cur !== undefined ? cur : w.default);
      const setter = projectOwned(slot, w.name) ? setProjectOwned(slot, w.name) : setInput(slot, w.name);
      const row = w.type === "BOOLEAN" ? c.toggle.default({ label: w.label || plain(w.name), hint: w.tooltip || "", checked: Boolean(value), disabled, onChange: setter })
        : c.settingsRow.default({ label: w.label || plain(w.name), hint: [w.tooltip, NO_FILES(slot, w) ? `No file found yet. Put it in ${folderFor(slot, w) ? `the "${folderFor(slot, w)}" folder` : "its folder"} inside FunUI/models on the backend computer, then press Refresh.` : ""].filter(Boolean).join(" "), control: widgetControl(disabled ? { ...w, disabled } : w, value, setter) });
      row.node.dataset.setting = `${slot.id}.${w.name}`;          // search finds this row by it
      const under = disabled ? [] : w.name === "veda_predictor" ? [vedaRow()] : w.name === "attention" ? attentionRows() : [];
      return [row, ...under];
    });
    const rows = drawn(fields.filter((w) => !w.group));
    const folds = [...new Set(fields.map((w) => w.group).filter(Boolean))].map((title) => folded(slot, title, drawn(fields.filter((w) => w.group === title)), spec));
    if (seeds.length && app.project && app.project.project && app.project.pref) rows.unshift(seedMode({ pref: (...x) => app.project.pref(...x), setPref: (k, v) => {
      const was = app.project.pref(k, true) !== false;
      together(async () => app.project.setPref(k, v), { changes: [{ label: "New seed every Generate", was, now: v }], undo: () => app.project.setPref(k, was) });
    } }, draw));
    if (seeds.length && stepsNote(ps)) rows.unshift(stepsNote(ps));
    return Object.assign([head, ...rows, ...(!rows.length && !folds.length && !bare ? [c.hint.default({ text: "Nothing to configure here." })] : [])], { folds });
  };

  // One node as a card: what it is, the one or two values that matter, and whether it needs attention.
  const summary = (slot) => {
    const spec = specs[slot.node];
    if (spec === undefined) return "Loading…";
    if (spec === null) return "Not installed";
    const first = (spec.widgets || [])[0], shown = (spec.widgets || []).map((w) => (slot.inputs || {})[w.name]).filter((v) => typeof v === "string" && v && v !== "default" && v !== "disabled" && v !== "None" && !fed(v)).slice(0, 2);
    if (ownSwitch(slot) && !ownSwitch(slot).on) return "Off";
    const files = (spec.widgets || []).filter((w) => w.file).map((w) => (slot.inputs || {})[w.name]);
    if (slot.module && !ownSwitch(slot) && files.length && files.every((v) => !v || v === "None")) return "nothing picked: off";
    if (first && first.type === "COMBO" && !(slot.inputs || {})[first.name]) return `${first.label || plain(first.name)} not set`;
    const own = (spec.widgets || []).find((w) => w.name === "enabled" && w.type === "BOOLEAN");          // a module with a switch of its own is on or off by that switch
    if (slot.module && own) return (slot.inputs || {}).enabled === undefined ? (own.default ? "On" : "Off") : (slot.inputs.enabled ? "On" : "Off");
    if (slot.module && !shown.length) return "nothing picked: off";          // a feature card with no file is not part of the run
    return shown.length ? shown.join(" · ") : `${(spec.widgets || []).length} setting${(spec.widgets || []).length === 1 ? "" : "s"}`;
  };
  // A server message about this slot: by its id, or refused by the name the person sees. The dot and the banner both use it.
  const mine = (t, id) => t.startsWith(`${id}:`) || t.startsWith(`${id}.`) || (id === "model" && /file, and none is picked\.$/.test(t))
    || ((slotsNow().find((s) => s.id === id) || {}).roles || []).some((r) => r.label && t.startsWith(`${r.label} is `));
  // A problem that names no slot first (a loop: "a feeds b feeds a") has no card of its own: its words are shown as they are,
  // and every slot it names counts as broken, so the simple view cannot hide it.
  const unclaimed = () => ps.incomplete().filter((t) => !slotsNow().some((x) => mine(t, x.id)));
  const namedIn = (id, texts) => texts.some((t) => new RegExp(`(^|[^\\w.])${id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\w])`).test(t));
  /** `known`: messages the page shows already. */
  function status(only, known = () => false) {
    const all = ps.incomplete(), refused = ps.refused(), notes = ps.saveNotes(), loose = unclaimed();
    const incomplete = only ? all.filter((t) => mine(t, only) && !known(t)) : all;
    const marked = only ? new Set() : mods.troubles(), bare = loose.filter((t) => !marked.has(t)).map(plainly);          // what no row can be marked for is said here in full
    return [refused.length ? c.banner.warn({ text: `Could not save: ${refused.join(" ")}` }) : null, notes.length ? c.banner.info({ text: notes.join(" ") }) : null,
      incomplete.length ? c.banner.warn({ text: only ? incomplete.map(plainly).join(" ") : [bare.length < incomplete.length ? "Not ready to generate yet: open what is marked in red to see what it needs." : "Not ready to generate yet.", ...bare].join(" ") }) : connected === false && !only ? c.banner.info({ text: "No backend connected. Connect one in Settings ▸ Backend to generate." }) : ps.queueable() && !only ? c.hint.default({ text: "Every slot is filled - this pipeline is ready to generate." }) : null];
  }

  async function card() {
    let url;
    try { url = URL.createObjectURL(await api.settingsCard(slotsNow(), app.project.project && app.project.project.name, app.theme && app.theme.get ? app.theme.get() : "dark")); } catch (err) { return say(`Could not render the card: ${err.message}`); }
    const win = c.modal.generic({ title: "Pipeline settings", size: "lg", body: c.viewer.media({ src: url, kind: "image" }), onClose: () => URL.revokeObjectURL(url) });
    win.setFooter({ actions: [c.button.sm({ label: "Save PNG", tone: "primary", onClick: () => app.dom.download(url, "funui-settings.png") })] });
  }

  // A window for one part: its rows are drawn again whenever the page is, so a choice shows its effect at once.
  // Windows can open on top of each other (a family of modules, then one module of it): each is redrawn with the page.
  let editors = [];
  const openEditor = (title, build) => {
    const stack = c.region.stack({ gap: "md" });
    const entry = { build, stack, win: null };
    const drop = () => { editors = editors.filter((x) => x !== entry); };
    if (ctx.push) {
      // A page of the Settings window: back and forward walk to it and away from it.
      ctx.push(title, () => ({ node: stack.node, destroy: () => { drop(); stack.node.remove(); } }));
    } else {
      entry.win = c.modal.stacked({ title, size: "md", sheet: true, body: stack, onClose: drop });
      entry.win.setFooter({ actions: [c.button.sm({ label: "Done", tone: "primary", onClick: () => entry.win.close("done") })] });
    }
    editors.push(entry);
    stack.node.addEventListener("focusout", () => setTimeout(() => { if (editors.length && !typing()) draw(); }));
    stack.set(build() || [c.hint.default({ text: "This part is no longer in the pipeline." })]);
  };
  const refreshEditor = () => editors.slice().forEach((e) => {
    const rows = e.build();
    if (rows) e.stack.set(rows);
    else if (e.win) e.win.close("done");
    else e.stack.set([c.hint.default({ text: "This part is no longer in the pipeline." })]);
  });
  // A module that brings a node of its own (files to pick, a model to load) shows it inside the module's window, not as a separate part.
  // `short` asks for one word on the module's row instead: what the node still needs, or nothing.
  const slotOf = (id, short, idle) => {
    const slot = visible().find((x) => x.module === id);
    if (!slot) return null;
    if (short) { const s = summary(slot); return /not set|nothing picked|Not installed/.test(s) ? s : null; }
    const block = slotBlock(slot, idle, true);
    return Object.assign([...status(slot.id, (t) => t.startsWith(`${slot.id}:`)), ...block.slice(1)].filter(Boolean), { folds: foldsOf(block) });
  };
  slotOf.own = (id) => { const nodes = (ps.modulesById()[id] || {}).nodes || [], slot = visible().find((x) => x.module === id || nodes.includes(x.node)); return slot ? ownSwitch(slot) : null; };
  const mods = moduleRows(app, openEditor, slotOf);
  const slotEditor = (slot) => openEditor(label(slot), () => {
    const live = visible().find((x) => x.id === slot.id);
    if (!live) return null;                                        // removed or swapped away
    return [...status(live.id), note ? c.banner.warn({ text: note }) : null, ...((block) => [...foldsOf(block), block.length > 1 ? c.inset.group({ rows: block.slice(1) }) : null])(slotBlock(live))].filter(Boolean);
  });

  /** Opens what the search found: a module, one of its settings, or a field of a part ("@part|field"). */
  const reveal = (id) => {
    if (!String(id).startsWith("@")) return mods.open(id, draw);
    const [part, name] = String(id).slice(1).split("|"), slot = visible().find((x) => x.id === part);
    if (!slot) return;
    if (mods.ids().has(slot.module)) mods.open(slot.module, draw); else slotEditor(slot);
    const show = (left) => { if (!gone && !app.dom.showSetting(`${part}.${name}`) && left) setTimeout(() => show(left - 1), 200); };          // the form may still be on its way
    setTimeout(() => show(10), 60);
  };

  // What a step of the history is called: the names and values as the screen shows them.
  const shownValue = (v, w) => {
    if (typeof v === "boolean") return v ? "On" : "Off";
    if (v === null || v === undefined || v === "") return "none";
    if (typeof v === "object") return null;
    const option = w && (w.options || []).find((o) => String(o.value) === String(v)), text = String((option && option.label) || (w && w.labels && w.labels[String(v)]) || v);
    return text.includes("\n") ? null : text.length > 32 ? `${text.slice(0, 31)}…` : text;
  };
  const nameOf = (ch) => {
    if (ch.label) return [ch.label, null];
    if (ch.module === "_off") return [{ all: "Disable all enhancements", camera: "Disable Movement infusion", guidance: "Disable all guidance" }[ch.name], null];
    if (ch.module) {
      const m = ps.modulesById()[ch.module] || {}, w = (m.settings || {})[ch.name], title = m.title || plain(ch.module);
      const its = (w && w.label) || plain(ch.name);
      return [ch.name === "enabled" || its === title ? title : `${title}: ${its}`, w];
    }
    const slot = slotsNow().find((s) => s.id === ch.slot), w = slot && ((specs[slot.node] || {}).widgets || []).find((x) => x.name === ch.name);
    if (!ch.name || !slot) return [slot ? label(slot) : plain(ch.slot), null];
    if (slot.module && ch.name === "enabled") return [label(slot), w];
    return [[w && w.group ? w.group : slot.module ? `${label(slot)}:` : "", (w && w.label) || plain(ch.name)].filter(Boolean).join(" "), w];
  };
  const undoText = (step) => {
    if (!step) return "Undo: no change to take back";
    if (step.changes.length > 1) return `Undo: ${step.changes.length} changes (${[...new Set(step.changes.map((x) => nameOf(x)[0]))].slice(0, 3).join(", ")}${step.changes.length > 3 ? ", ..." : ""})`;
    const ch = step.changes[0], [name, w] = nameOf(ch), was = shownValue(ch.was, w), now = shownValue(ch.now, w);
    return `Undo: ${name}${was && now && was !== now ? `, ${was} to ${now}` : ""}`;
  };

  // Two small buttons above every page of this section.
  const refreshBtn = c.button.sm({ icon: "refresh", label: "", tone: "ghost", disabled: true, onClick: async () => {
    refreshBtn.setBusy(true);
    try {
      again = true;
      await ps.ensureLoaded();
      await describe();
      await mods.load(true);
    } finally { refreshBtn.setBusy(false); }
    draw();
  } });
  const undoBtn = c.button.sm({ icon: "undo", label: "", tone: "ghost", disabled: true, onClick: async () => {
    undoBtn.setBusy(true);
    let why = "";
    try { why = await app.pipelineHistory.undo(); } catch (err) { why = err.message; } finally { undoBtn.setBusy(false); }
    say(why);
  } });
  const tools = () => {
    const step = app.pipelineHistory ? app.pipelineHistory.last() : null;
    refreshBtn.setDisabled(!connected);
    refreshBtn.node.title = connected ? "Refresh: look again at the model files the backend has" : "No backend connected";
    undoBtn.setDisabled(!step);
    undoBtn.node.title = undoText(step);
  };
  const askBackend = async () => {
    const before = connected;
    try { connected = (await api.backend()).phase === "connected"; } catch { connected = false; }
    if (!gone && connected !== before && (before !== null || !connected)) draw(); else if (!gone) tools();
  };

  function draw() {
    if (gone) return;
    tools();
    if (ps.loading() || (reading && !ps.loadError())) return page.set([c.hint.busy({ text: "Loading…" })]);
    if (ps.loadError()) return page.set([c.banner.warn({ text: `Could not load models & pipeline: ${ps.loadError()}` }),
      c.inset.group({ rows: [c.inset.link({ label: "Refresh", note: "Try loading the pipeline again", onClick: async () => { await ps.ensureLoaded(); draw(); } })] })]);
    const slots = visible();
    const everything = false;       // v6 has no nodes to add, swap or rewire: only what needs a choice is listed
    const loose = unclaimed();
    const needs = (x) => specs[x.node] === null || ps.incomplete().some((t) => mine(t, x.id)) || namedIn(x.id, loose);
    const owned = mods.ids();
    const chosen = slots.filter((x) => !(x.module && owned.has(x.module)) && needsChoice(x, specs[x.node], needs(x)));
    const shown = everything ? slots.filter((x) => !(x.module && owned.has(x.module))) : chosen;
    const linkOf = (x) => c.inset.link({ id: x.id, tone: (ps.skipped && ps.skipped() || {})[x.id] ? "neutral" : needs(x) ? "danger" : "neutral", label: label(x), value: summary(x), onClick: () => slotEditor(x) });
    // Numbered parts of one kind (reference_1, reference_2, ...) are one row that opens the list of them.
    const kind = (x) => (/_\d+$/.test(x.id) ? x.id.replace(/_\d+$/, "") : "");
    const counts = {};
    shown.forEach((x) => { if (kind(x)) counts[kind(x)] = (counts[kind(x)] || 0) + 1; });
    const foldRow = (k, first) => {
      const title = label(first).replace(/\s*\([^)]*\)\s*$/, "").replace(/[\s_]*\d+$/, "") || k;
      const members = () => visible().filter((y) => kind(y) === k);
      return c.inset.link({ label: title, tone: members().some(needs) ? "danger" : "neutral", value: `${members().length} parts`,
        onClick: () => openEditor(title, () => [c.inset.group({ rows: members().map(linkOf) })]) });
    };
    const rowsOf = (list) => { const seen = new Set(); return list.flatMap((x) => { const k = kind(x); if (!k || counts[k] < 2) return [linkOf(x)]; if (seen.has(k)) return []; seen.add(k); return [foldRow(k, x)]; }); };
    const modelRows = [...rowsOf(shown), ...mods.modelRows(draw)];
    const modelGroups = modelRows.length ? [c.inset.group({ label: "Model", rows: modelRows })] : [];
    const waiting = mods.waiting();
    page.set([note ? c.banner.warn({ text: note }) : null, ...status(),
      waiting.length ? c.banner.info({ text: `Installing ${waiting.map((a) => a.title).join(", ")} now. FunUI asks before restarting when the install is finished.` }) : null,
      !slots.length ? c.emptyState.default({ icon: "hexagon", title: "No pipeline loaded", hint: "Is a backend connected (Settings ▸ Backend)?" }) : null,
      ...modelGroups, ...mods.groups(draw), ps.setAllOff ? c.inset.group({ label: "Advanced", rows: [mods.master(draw)] }) : null].filter(Boolean));
    refreshEditor();
  }
  // A redraw while a box has focus would eat what is being typed: it waits for the focus to leave.
  const typing = () => app.dom.typingIn(page.node) || editors.some((e) => app.dom.typingIn(e.stack.node));
  page.node.addEventListener("focusout", () => setTimeout(() => { if (!typing()) draw(); }));
  if (ctx.setTools) ctx.setTools([refreshBtn, undoBtn]);
  draw();
  askBackend();
  mods.load().then(draw);
  const unstep = app.pipelineHistory ? app.pipelineHistory.on(tools) : null;
  const unhear = app.on ? app.on((what) => { if (what === "backend") { askBackend(); again = true; describe().then(() => { if (!typing()) draw(); }); } if (what === "installs") mods.load(true).then(() => { if (!typing()) draw(); }); }) : null;
  ps.ensureLoaded().then(async () => { try { await describe(); } finally { reading = false; } if (ps.refreshControl) await ps.refreshControl(); draw(); });
  off = ps.subscribe(() => {
    if (!typing()) { describe().then(draw); }
  });
  return { node: page.node, reveal, destroy: () => { gone = true; off && off(); unhear && unhear(); unstep && unstep(); editors.slice().forEach((e) => e.win && e.win.close("done")); page.node.remove(); } };
};
