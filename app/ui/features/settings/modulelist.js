// The modules half of "Models & pipeline": one chevron row per module, most used first, and a window for each that holds its
// on/off switch, its install state and every setting it offers. (The old Modules and Engine pages are folded into this.)
import { composer as c } from "../../composer/composer.js";
import { RESTART_HINT } from "../addons/index.js";
import { plainly } from "../../shell/plainly.js";
import { chooser, settingRow, settingsShown } from "./field.js";

// Which kind of module comes first: what changes the picture most, then what supports it.
const ORDER = [["model", "Model"], ["sampling", "Sampling"], ["guidance", "Guidance"], ["conditioning", "Conditioning"], ["post", "Post"], ["system", "System"], ["", "Other"]];

// The settings a person edits here: the app writes the others itself, and Project settings holds the project's own.
const shownSetting = (spec) => spec.home !== "project" && spec.home !== "app";

export const moduleRows = (app, edit, slotOf = () => null) => {
  const ps = app.pipeline;
  let addons = [];
  const loadAddons = (fresh = false) => !app.api.addons ? Promise.resolve() : app.api.addons(fresh).then((a) => { addons = a; }).catch(() => {});
  const attention = () => addons.filter((a) => a.kind === "attention");
  const remember = (id, on) => { const now = app.project.pref("addons", []) || [], next = on ? [...new Set([...now, id])] : now.filter((i) => i !== id); app.project.setPref("addons", next); };
  const name = (m) => m.title || m.id;
  // A module's own on/off, wherever it keeps it: null for one that has none (it runs unless the project left it out).
  const ownOf = (m, values) => ("enabled" in (m.settings || {})
    ? { on: Boolean((values[m.id] || {}).enabled), hint: m.settings.enabled.hint || "", set: (v) => ps.setModuleValue(m.id, "enabled", v) }
    : (slotOf.own && slotOf.own(m.id)) || null);
  // What keeps the run from starting because of this module, in the words of the check.
  const troubleOf = (m) => (ps.incomplete ? ps.incomplete() : []).filter((t) => t.startsWith(`module.${m.id}:`) || (t.startsWith(name(m)) && /^(['’]s)?[:\s]/.test(t.slice(name(m).length))));

  // A module that lives on this computer (the Taste key) has settings but no switch and nothing for the backend to run: it is always listed.
  const localOnly = (m, control) => !control[m.id] && Object.values(m.settings || {}).some(shownSetting);

  // What such a module holds, for its row: the name typed in it, and the switches that are on.
  const kept = (m, values) => Object.entries(m.settings || {}).map(([key, spec]) => { const v = (values[m.id] || {})[key]; return spec.type === "bool" ? (v ? spec.label : "") : String(v ?? "").trim(); }).filter(Boolean).join(" · ");

  /** Every module this machine knows: those in the pipeline, then add-ons that can be installed or are switched off. */
  function entries() {
    if (!ps.control || !ps.modulesById) return [];          // a pipeline that does not list modules
    const control = ps.control(), ok = ps.usefulness(), values = ps.currentValues();
    const own = Object.values(ps.modulesById()).filter((m) => localOnly(m, control) || (control[m.id] && control[m.id].controllable));
    const list = own.map((m) => {
      const held = (control[m.id] || {}).quarantine;
      // Two separate things. Enabled or disabled is whether the backend is told about the module: its switch here, or "Disable all".
      // Active or inactive is whether the feature is applied in a run: "on" when it is, "idle" when its own "enabled" setting is off
      // or what it needs is not in the pipeline. An idle module is still enabled.
      const off = !localOnly(m, control) && (ps.allOff() || ps.isOff(m.id));
      const addon = addons.find((x) => x.id === m.id);          // a module that comes with an add-on: not usable until the add-on is on the backend
      const missing = addon && addon.state !== "installed" && addon.state !== "disabled";
      const sw = ownOf(m, values), trouble = !off ? troubleOf(m) : [];
      const idle = !held && !off && (!ok(m) || (localOnly(m, control) && !kept(m, values)) || (sw && !sw.on) || Boolean(slotOf(m.id, true)));
      return { kind: "module", id: m.id, m, holds: localOnly(m, control) ? kept(m, values) || "None" : "", title: name(m), trouble, blocked: m.blocked && !(sw && sw.on && !off) ? m.blocked : "", category: m.category || "", family: m.family || "", state: held || (missing && addon.failed) ? "failed" : missing ? (addon.state === "restart_required" ? "restart" : addon.installing === true ? "installing" : "available") : off ? "off" : idle ? "idle" : "on", held, addon: missing ? addon : null };
    });
    const ids = new Set(list.map((e) => e.id));
    for (const a of addons) if (a.kind !== "attention" && !ids.has(a.id)) list.push({ kind: "addon", id: a.id, a, title: a.title, category: a.category || "", state: a.state === "installed" ? "on" : a.state === "pending" ? "installing" : a.state === "restart_required" ? "restart" : a.state === "disabled" ? "off" : a.failed ? "failed" : "available" });
    return list;
  }
  // On is what takes part in a run. "Disabled" is only what "Disable all enhancements" holds back.
  const VALUE = { on: "On", idle: "Off", get off() { return ps.allOff() ? "Disabled" : "Off"; }, failed: "Failed", installing: "Installing…", restart: "Restart needed", available: "Not installed" };
  // A list that is open keeps the places its rows had when it was opened, so a row does not move away after its module is switched.
  const keepOrder = () => {
    let first = null;
    return (list, idOf) => {
      first ||= list.map(idOf);
      const place = (x) => { const at = first.indexOf(idOf(x)); return at < 0 ? first.length : at; };
      return [...list].sort((a, b) => place(a) - place(b));
    };
  };
  const RANK = { failed: 0, on: 1, idle: 2, installing: 3, restart: 3, off: 4, available: 5 };          // what is in use first, what is not installed last

  const flip = async (a, on, redraw) => {
    try {
      addons = await app.api.setAddon(a.id, on); remember(a.id, on);
      if (on && addons.some((x) => x.id === a.id && x.state === "pending")) c.toast.info({ text: `${a.title} is being installed. FunUI will ask before restarting when the install finishes.`, duration: 10000 });
    } catch (err) { c.toast.warn({ text: `Could not change ${a.title}: ${err.message}` }); }
    redraw();
  };

  /** The rows inside a module's window. */
  function detail(e, redraw) {
    const install = (a) => {
      if (a.state === "restart_required") return c.inset.group({ rows: [c.settingsRow.default({ label: "Restart needed", hint: "Available after a backend restart.",
        control: c.button.sm({ label: "Restart…", tone: "primary", disabled: app.installs?.state?.phase === "installing", onClick: () => app.maintenance.restart() }) })] });
      const installing = a.installing === true, failed = a.failed ? `Could not install: ${a.failed}` : null;
      // Not on the backend: an Install button, always there, so a failed or stuck install can be tried again.
      return c.inset.group({ rows: [c.settingsRow.default({ label: installing ? "Installing…" : failed ? "Install failed" : "Not installed",
        hint: [installing || failed ? null : "This module is not installed on the connected backend yet.", a.hint, installing ? RESTART_HINT : null, failed].filter(Boolean).join("\n"),
        control: c.button.sm({ label: failed ? "Try again" : "Install", tone: "primary", disabled: installing, onClick: () => flip(a, true, redraw) }) })] });
    };
    if (e.kind === "addon") {
      const a = addons.find((x) => x.id === e.id) || e.a, here = a.state === "installed" || a.state === "disabled";
      if (!here) return [install(a)];
      return [c.inset.group({ rows: [c.toggle.default({ label: a.title, hint: [a.hint, a.state === "pending" ? RESTART_HINT : null].filter(Boolean).join("\n"),
        checked: a.state === "installed", onChange: (on) => flip(a, on, redraw) })] })];
    }
    const wanted = e.addon && (addons.find((x) => x.id === e.id) || e.addon);
    if (wanted && wanted.state !== "installed" && wanted.state !== "disabled") return [install(wanted)];
    const m = e.m, control = ps.control()[m.id] || {}, values = ps.currentValues();
    const sw = ownOf(m, values), here = !ps.allOff() && !ps.isOff(m.id), running = here && (!sw || sw.on), held = m.blocked && !running ? m.blocked : "";
    // One switch for the module: its own when it has one, else whether this project leaves it out. An older project can hold both.
    const turn = async (to) => {
      const make = async () => { if (sw ? to && ps.isOff(m.id) : true) await ps.setOff(m.id, !to); if (sw) await sw.set(to); };
      await (app.pipelineHistory ? app.pipelineHistory.together(make) : make());
      redraw();
    };
    const change = async (id, key, value) => { await ps.setModuleValue(id, key, value); redraw(); };
    const local = !ps.control()[m.id];          // lives on this computer: no switch to show
    const head = local ? null : control.quarantine
      ? c.settingsRow.default({ label: "Failed while generating", hint: `Off after a failure: ${control.quarantine.reason || "an error"}`,
        control: c.button.sm({ label: "Turn back on", tone: "ghost", onClick: async () => {
          try { await app.api.releaseModule(m.id); } catch (err) { c.toast.warn({ text: `Could not turn ${name(m)} back on: ${err.message}` }); }
          await ps.refreshControl(); redraw();
        } }) })
      : c.toggle.default({ label: name(m), hint: ps.allOff() ? "Off: all enhancements are disabled" : `${(sw && sw.hint) || "It runs unless you switch it off here."} The switch counts for this project only.`,
        checked: running, disabled: ps.allOff() || Boolean(held), onChange: turn });
    if (head && head.node) head.node.dataset.setting = `${m.id}.enabled`;
    const on = local || (!control.quarantine && here);
    const rows = settingsShown(values, m.id, m.settings, !on || Boolean(held)).filter(([key, spec]) => key !== "enabled" && shownSetting(spec)).map(([key, spec]) => {
      const row = settingRow(m.id, key, spec, values, change, chooser(app));
      if (row && row.node) row.node.dataset.setting = `${m.id}.${key}`;          // search finds this row by it
      return row;
    });
    const files = slotOf(m.id, false, !on || Boolean(held));          // the node this module brings (a file to pick, a model to load): it is part of the module now
    const trouble = on ? troubleOf(m) : [];
    return [trouble.length ? c.banner.warn({ text: trouble.map(plainly).join(" ") }) : null, held ? c.banner.info({ text: held }) : null, head ? c.inset.group({ rows: [head] }) : null, ...((files && files.folds) || []), files && files.length ? c.inset.group({ label: "Options", rows: files }) : null, rows.length ? c.inset.group({ label: "Settings", rows }) : null].filter(Boolean);
  }

  /** A row for one module: its state, and a window with everything it offers. */
  const rowOf = (e, redraw) => c.inset.link({ tone: e.state === "failed" || (e.trouble || []).length ? "danger" : "neutral", label: e.title,
    value: e.blocked ? "Not available" : ((e.state === "on" || e.state === "idle") && e.kind === "module" && (e.holds || slotOf(e.id, true))) || VALUE[e.state],
    onClick: () => edit(e.title, () => detail(entries().find((x) => x.id === e.id) || e, redraw)) });

  /** Modules that share a family (Taste, Block, ...) are one row that opens the list of them. */
  const familyRow = (family, members, redraw) => {
    const on = members.filter((e) => e.state === "on").length, disabled = members.filter((e) => e.state === "off").length, failed = members.some((e) => e.state === "failed"), trouble = members.some((e) => (e.trouble || []).length);
    return c.inset.link({ tone: failed || trouble ? "danger" : "neutral", label: family, value: failed ? "Failed" : on ? (on === members.length ? "On" : `${on} of ${members.length} on`) : disabled === members.length ? VALUE.off : "Off",
      onClick: () => { const seated = keepOrder(); edit(family, () => {
        const now = entries().filter((e) => e.family === family);
        return [c.inset.group({ rows: seated(now.sort((a, b) => RANK[a.state] - RANK[b.state] || a.title.localeCompare(b.title)), (e) => e.id).map((e) => rowOf(e, redraw)) })];
      }); } });
  };

  /** The kinds of module, each with the rows it holds; a family sits once, under the first kind that has one of its members. */
  function parts(redraw) {
    const all = entries(), kinds = ORDER.map(([key]) => key);
    const families = {};
    for (const e of all) if (e.family) (families[e.family] ||= []).push(e);
    const real = Object.keys(families).filter((f) => families[f].length > 1);
    const home = (f) => kinds.find((k) => families[f].some((e) => e.category === k));
    return ORDER.map(([key, label]) => {
      const alone = all.filter((e) => e.category === key && !real.includes(e.family)).sort((a, b) => RANK[a.state] - RANK[b.state] || a.title.localeCompare(b.title));
      const fams = real.filter((f) => home(f) === key).sort();
      if (!alone.length && !fams.length) return null;
      const members = [...fams.flatMap((f) => families[f]), ...alone];
      const seats = [...fams.map((f) => ({ id: `family ${f}`, row: () => familyRow(f, families[f], redraw) })), ...alone.map((e) => ({ id: e.id, row: () => rowOf(e, redraw) }))];
      return { key, label, members, seats, rows: seats.map((s) => s.row()) };
    }).filter(Boolean);
  }

  /** One row per kind of module (Sampling, Guidance, ...). Each opens its own page with that kind's modules, so this page stays short. */
  function groups(redraw) {
    const list = parts(redraw).filter((p) => p.key !== "model");
    const restart = app.installs && app.installs.state && app.installs.state.restart_needed;
    const installing = app.installs && app.installs.state && app.installs.state.phase === "installing";
    const reminder = restart ? c.inset.group({ label: "Backend", rows: [c.settingsRow.default({
      label: "Restart needed for add-ons",
      hint: "Installed add-ons will be available after a backend restart. You can keep generating on the current backend until then.",
      control: c.button.sm({ label: "Restart…", tone: "primary", disabled: installing, onClick: () => app.maintenance.restart() }),
    })] }) : null;
    if (!list.length) return reminder ? [reminder] : [];
    return [reminder, c.inset.group({ label: "Features", rows: list.map((p) => {
      const on = p.members.filter((e) => e.state === "on").length, failed = p.members.some((e) => e.state === "failed"), trouble = p.members.some((e) => (e.trouble || []).length);
      return c.inset.link({ tone: failed || trouble ? "danger" : "neutral", label: p.label, value: failed ? "Failed" : on ? `${on} of ${p.members.length} on` : "Off",
        onClick: () => { const seated = keepOrder(); edit(p.label, () => [c.inset.group({ rows: seated((parts(redraw).find((x) => x.key === p.key) || { seats: [] }).seats, (s) => s.id).map((s) => s.row()) })]); } });
    }) })].filter(Boolean);
  }

  const ALL = "Disable all enhancements";
  const master = (redraw) => {
    const row = c.toggle.default({ label: ALL, hint: "Switches every module off at once, so you can compare with and without them. Your choices are kept; switch it back off to restore them.",
      checked: ps.allOff(), onChange: (on) => ps.setAllOff(on).then(redraw) });
    row.node.dataset.setting = "all";
    return row;
  };
  /** What the check says about modules: each has its row marked in red. */
  const troubles = () => new Set(entries().flatMap((e) => e.trouble || []));
  const ids = () => new Set(entries().filter((e) => e.kind === "module").map((e) => e.id));
  // Search: every module, and every setting of every module by its own name. -> [{id, label, hint, keywords}]. A setting's id is "module|setting".
  const kindOf = (category) => (ORDER.find(([k]) => k === category) || ORDER[ORDER.length - 1])[1];
  // A typed word matches the start of a word in a name ("up" finds Upscale, not Setup or "speed up" in a hint).
  const words = (text) => text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  const starts = (text, w) => words(text).some((h) => h.startsWith(w));
  const find = (q) => { if (!words(q).length) return []; const values = ps.currentValues(); return [...(ps.setAllOff ? [{ id: "all", label: ALL, hint: "Advanced", keywords: "" }] : []), ...entries().filter((e) => e.kind === "module" || e.kind === "addon").flatMap((e) => {
    const where = [e.family, kindOf(e.category)].filter(Boolean)[0] || "";
    const found = [{ id: e.id, label: e.title, hint: where, keywords: `${e.id} ${e.family} ${e.category}` }];
    const drawn = e.m && !e.addon;          // a module that is not installed draws no setting rows; one that is off draws them greyed out
    for (const [key, spec] of drawn ? settingsShown(values, e.id, e.m.settings) : []) {          // a setting hidden by another one's value is not offered either
      if (!shownSetting(spec) || key === "enabled") continue;          // the module's own switch is the module itself
      found.push({ id: `${e.id}|${key}`, label: spec.label || key, hint: `${e.title} · ${kindOf(e.category)}`, keywords: `${key} ${e.id}` });
    }
    return found;
  }), ...parted(q)].filter((i) => i.own || words(q).every((w) => starts(`${i.label} ${i.keywords}`, w))); };
  // The fields of the parts themselves (Weights, Precision, a LoRA's Strength). Of numbered groups the first one stands for all.
  // One word at least must be of the field's own name: the part's name alone finds the part, not everything in it.
  const parted = (q) => (slotOf.fields ? slotOf.fields() : []).filter((f) => words(q).some((w) => starts(f.label, w)) && words(q).every((w) => starts(`${f.label} ${f.where}`, w)))
    .map((f) => ({ id: f.id, label: f.label, hint: f.where, own: true }));
  // Opens a module's window; for a setting, then scrolls to that row and marks it for a moment.
  const open = (id, redraw) => {
    if (id === "all") return void setTimeout(() => app.dom.showSetting("all"), 60);
    const [moduleId, key] = String(id).split("|");
    const e = entries().find((x) => x.id === moduleId);
    if (!e) return;
    edit(e.title, () => detail(entries().find((x) => x.id === moduleId) || e, redraw));
    if (!key) return;
    setTimeout(() => app.dom.showSetting(`${moduleId}.${key}`), 60);
  };
  const modelRows = (redraw) => parts(redraw).find((p) => p.key === "model")?.rows || [];
  return { load: loadAddons, attention, modelRows, groups, master, ids, troubles, find, open, waiting: () => addons.filter((a) => a.state === "pending") };
};
