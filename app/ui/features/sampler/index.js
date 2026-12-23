// "Sampler": the pipeline's steps, sampler and scheduler (the inputs its preset marks as sampling) and Engine ▸ Sampling's
// settings, one click away in a thin window over the timeline. Same pipeline and values tree as those pages, so they cannot
// disagree. Absent when the pipeline marks no sampling input and no module has a sampling setting.
import { typedKey } from "../../shell/rating_keys.js";
import { offer } from "../../shell/actions.js";
import { composer as c } from "../../composer/composer.js";
import { seedMode, settingRow, settingsShown, stepsNote } from "../settings/field.js";
import { familyOf } from "../../shell/frame_grid.js";
import { widgetControl } from "../settings/models.js";
import { foldMemory } from "../../shell/folds.js";

export default {
  id: "sampler",
  mount: "timeline.status",
  needs: ["pipeline", "dom"],
  setup({ host, app }) {
    const ps = app.pipeline;
    let pop = null, specs = {}, specsOf = "", unreadable = false;
    const memory = foldMemory(() => (app.project && app.project.project && app.project.project.id ? `sampler:${app.project.project.id}` : null));          // open sections are remembered per project
    const folds = {};               // which module sections are open, kept across redraws
    const latest = {};              // per input, the value whose save is still on its way: newer than the slot
    const sampling = () => { const ok = ps.usefulness(); return ps.activeModules().filter((m) => (m.category || "") === "sampling" && Object.keys(m.settings || {}).length && ok(m)); };
    const marked = () => (ps.slots() || []).flatMap((slot) => (slot.roles || []).filter((r) => r.at === "generation.sampling" && r.input && !Array.isArray((slot.inputs || {})[r.input])).map((role) => ({ slot, role })));
    const seeds = () => (ps.slots() || []).flatMap((slot) => (slot.roles || []).filter((r) => r.at === "generation.seed" && r.input).map((role) => ({ slot, role })));
    const describe = async () => {
      if (familyOf(ps.slots()) !== specsOf) { specsOf = familyOf(ps.slots()); specs = {}; }
      const missing = [...new Set([...marked(), ...seeds()].map(({ slot }) => slot.node))].filter((n) => !(n in specs));
      if (missing.length) try { Object.assign(specs, (await app.api.describeNodes(missing, false, specsOf)).nodes || {}); unreadable = false; } catch { unreadable = true; }   // asked again on the next change
    };
    const setter = ({ slot, role }) => async (v) => {            // compared with the newest value: the one drawn may be several saves old
      const key = `${slot.id}.${role.input}`;
      const now = (ps.slots() || []).find((s) => s.id === slot.id) || slot;
      if (JSON.stringify(key in latest ? latest[key] : (now.inputs || {})[role.input]) === JSON.stringify(v)) return;
      latest[key] = v;
      await ps.save({ inputs: { [slot.id]: { [role.input]: v } } });
      if (ps.settled) await ps.settled();       // a save queued behind another returns before it lands
      if (latest[key] !== v) return;            // a newer edit of this input is the one that counts
      delete latest[key];                       // landed or not, the slot is the truth again
      const after = (ps.slots() || []).find((s) => s.id === slot.id) || {};
      if (JSON.stringify((after.inputs || {})[role.input]) !== JSON.stringify(v)) {      // not saved: show what will really run, and why
        c.toast.warn({ text: [...(ps.saveNotes ? ps.saveNotes() : [])].find((n) => /could not save/i.test(n)) || `${role.label || role.input} was not saved.` });
        draw();
      }
    };
    const inputRow = ({ slot, role }, under = false) => {
      const w = ((specs[slot.node] || {}).widgets || []).find((x) => x.name === role.input);
      if (!w) return null;
      const set = setter({ slot, role });
      return c.settingsRow.default({ under, label: role.label || w.name, hint: w.tooltip || "", control: widgetControl({ ...w, name: role.label || w.name }, (slot.inputs || {})[role.input] ?? w.default, set) });
    };
    // Seed: fresh every Generate (the default), or the seed node's own number, so the same settings give the same clip.
    const seedRows = () => {
      const p = app.project, list = seeds();
      if (!list.length || !p || !p.project) return [];
      const fresh = p.pref("random_seed", true) !== false, last = app.lastRun && app.lastRun.seed;
      const keep = () => { p.setPref("random_seed", false); Promise.all(list.map((x) => setter(x)(last))).then(draw); };
      // A new fixed seed: a random number inside what the seed input accepts, kept from now on so the clip can be repeated.
      const randomize = () => {
        p.setPref("random_seed", false);
        const w = ((specs[list[0].slot.node] || {}).widgets || []).find((y) => y.name === list[0].role.input) || {};
        const lo = Number.isFinite(w.min) ? w.min : 0, hi = Math.min(Number.isFinite(w.max) ? w.max : 2 ** 31 - 1, Number.MAX_SAFE_INTEGER);
        const seed = lo + Math.floor(Math.random() * (hi - lo + 1));          // one number for every seed input
        Promise.all(list.map((x) => setter(x)(seed))).then(draw);
      };
      const dice = c.button.sm({ label: "Randomize", tone: "ghost", title: "Pick a new random seed and keep it, so the clip can be repeated", onClick: randomize });
      const used = Number.isInteger(last);
      const tools = c.toolbar.default({ items: [c.button.sm({ label: "Use last", tone: "ghost", disabled: !used, title: used ? `Use ${last} from now on` : "Nothing was generated since the page was opened", onClick: keep }), dice] });
      return [seedMode(p, draw),
        ...(fresh ? [] : list.map((x) => inputRow(x, true))),
        c.settingsRow.default({ under: true, label: "Pick a seed", hint: used ? `The seed of the last clip generated: ${last}.` : "Randomize picks a new one and keeps it. After a clip is made, Use last takes the seed of that clip.", control: tools })];
    };
    const button = c.button.sm({ icon: "gauge", label: "Sampler", tone: "neutral", title: "Steps, sampler, scheduler and sampling settings: one click, no modal.", onClick: () => (pop ? pop.close() : open()) });
    button.node.hidden = true;
    button.node.dataset.row = "sampler";        // the Composer button keeps this one right before itself
    host.append(button.node);

    const body = c.region.stack({ gap: "md" });
    const draw = () => {
      if (ps.loading()) return body.set([c.hint.busy({ text: "Loading…" })]);
      if (ps.loadError()) return body.set([c.banner.warn({ text: `Could not load: ${ps.loadError()}` })]);
      const mods = sampling(), values = ps.currentValues();
      const change = async (id, name, value) => {
        await ps.setModuleValue(id, name, value);
        if (ps.settled) await ps.settled();
        const why = (ps.saveNotes ? ps.saveNotes() : []).find((n) => /could not save/i.test(n));
        if (why) c.toast.warn({ text: why });          // refused, or not saved: said here, not only on the Engine page
        draw();
    };
      const rows = [...marked().map(inputRow), ...seedRows()];
      const unread = marked().length && !rows.some(Boolean) && (unreadable || marked().every(({ slot }) => slot.node in specs)) ? [c.hint.default({ text: "Steps, sampler and scheduler could not be read from the pipeline: change them in Settings ▸ Models & Pipeline." })] : [];
      // Steps, sampler, scheduler and seed stay pinned on top; each sampling module is one folded line saying whether it is on.
      const on = (m) => (values[m.id] || {}).enabled === true;
      const moduleRows = (m) => {
        const controls = settingsShown(values, m.id, m.settings)
          .map(([name, spec]) => settingRow(m.id, name, spec, values, change));
        if (m.id === "attention_steering" || m.id === "shot_memory") {
          const title = m.id === "shot_memory" ? "Shot memory" : "Attention steering";
          const model = (ps.slots() || []).find((s) => s.id === "model")?.inputs?.denoiser;
          const typed = typedKey(ps), key = typed || m.ratingKeys?.[model], where = typed ? `the Taste key “${typed}”` : `“${model}”`;
          const reset = c.button.sm({ icon: "trash", label: "Delete stored ratings", tone: "danger",
            disabled: !key, title: key ? `Forgets what ${title} learned for ${where}` : "Select a model first",
            onClick: async () => {
              if (!key || !(await c.modal.dialogue({ title: "Delete stored ratings?",
                message: `Forget ${title} ratings and pending examples for ${where} across all projects on this computer? Scene ratings and everything else learned stay unchanged. This cannot be undone.`,
                tone: "danger", confirmLabel: "Delete" }).result)) return;
              try {
                await app.api.clearTasteKind(key, m.id);
                c.toast.info({ text: `${title} will start fresh for ${where}.` });
              } catch (err) { c.toast.warn({ text: err.message }); }
            } });
          controls.push(c.toolbar.default({ items: [reset], label: `${title} ratings` }));
        }
        return controls;
      };
      const group = (m) => c.inset.fold({ label: m.title || m.id, summary: on(m) ? "on" : "off", on: on(m), open: Boolean(memory.get(m.id) ?? folds[m.id]), onToggle: (o) => { folds[m.id] = o; memory.set(m.id, o); },
        rows: moduleRows(m) });
      const pinned = [stepsNote(ps), ...rows].filter(Boolean);
      body.set([...unread, pinned.length ? c.inset.group({ rows: pinned }) : null,
        mods.length ? c.label.section({ text: "Features" }) : null, ...mods.map(group)].filter(Boolean));
    };
    const typing = () => app.dom.typingIn(body.node);
    const off = ps.subscribe(() => { if (pop && !typing()) describe().then(draw); });
    const show = () => { button.node.hidden = !sampling().length && !marked().length && !seeds().length; if (button.node.hidden && pop) pop.close(); };
    ps.ensureLoaded().then(show);
    const offShow = ps.subscribe(show);

    function open() {
      draw();
      if (ps.reloadModules) ps.reloadModules().then((ok) => { if (ok && pop) draw(); });          // the files a setting picks from (an adapter) are asked of the backend now
      pop = c.popover.anchored({ anchor: button, body, side: "top", align: "end", onClose: () => { pop = null; } });
      describe().then(() => { if (pop) draw(); });
    }
    const offered = offer(app, { id: "sampler", hint: "Opens the window with steps, sampler and seed.", label: "Sampler", icon: "gauge", run: () => { if (!button.node.hidden) (pop ? pop.close() : open()); } });
    return () => { off(); offShow(); offered(); if (pop) pop.close(); button.node.remove(); };
  },
};
