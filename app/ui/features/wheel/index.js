// The picker wheel: press the middle mouse button anywhere and every offered action fans out under the pointer; release on one to run it.
import { composer as c } from "../../composer/composer.js";
import { offer } from "../../shell/actions.js";
import { allReferences, clearReferences } from "../../shell/edits.js";

// Saved with the project (a new rental has an empty browser); the browser copy is only the starting point for a project that has no choice yet. enabled null = everything offered except the opt-in actions.
const KEY = "funui_wheel";
const clean = (p) => ({ shape: p.shape === "half" ? "half" : "full", side: p.side === "left" ? "left" : "right", enabled: Array.isArray(p.enabled) ? p.enabled : null });
const fromBrowser = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
export function readPrefs(app) {
  const saved = app && app.project && app.project.pref ? app.project.pref("wheel", null) : null;
  return clean(saved && typeof saved === "object" ? saved : fromBrowser());
}
function writePrefs(app, p) {
  if (app.project && app.project.setPref) app.project.setPref("wheel", p);
  try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* private window: lasts until reload */ }
}

export default {
  id: "wheel",
  mount: "menubar.menus",
  needs: ["project", "dom"],
  setup({ app }) {
    let wheel = null;
    const offs = [
      offer(app, { id: "undo", label: "Undo", icon: "undo", run: () => app.project.undo() }),
      offer(app, { id: "redo", label: "Redo", icon: "redo", run: () => app.project.redo() }),
      offer(app, { id: "models", label: "Models & Pipeline", icon: "cube", when: () => Boolean(app.openSettings), run: () => app.openSettings("models") }),
    ];
    const p = () => app.project, pipe = () => app.pipeline;
    const say = (text) => c.toast.info({ text });
    const frozen = () => Boolean(((pipe().currentValues?.() || {}).taste || {}).freeze);
    const toggles = [
      offer(app, { id: "all-off", optIn: true, hint: "Runs without any module, to compare.", icon: "ban", get label() { return pipe().allOff() ? "Enable enhancements" : "Disable all enhancements"; },
        when: () => Boolean(pipe() && pipe().allOff && pipe().setAllOff),
        run: async () => { const on = !pipe().allOff(); await pipe().setAllOff(on); say(on ? "All enhancements disabled: runs are plain" : "Enhancements enabled again"); } }),
      offer(app, { id: "guidance-off", optIn: true, hint: "Leaves out only the modules of the Guidance group.", icon: "compass", get label() { return pipe().guidanceOff?.() ? "Enable guidance enhancements" : "Disable all guidance enhancements"; },
        when: () => Boolean(pipe() && pipe().guidanceOff && pipe().setGuidanceOff),
        run: async () => { const on = !pipe().guidanceOff(); await pipe().setGuidanceOff(on); say(on ? "Guidance enhancements disabled" : "Guidance enhancements enabled again"); } }),
      offer(app, { id: "camera-off", optIn: true, hint: "Leaves the prompt as you wrote it, without added camera moves.", icon: "camera", get label() { return pipe().cameraOff?.() ? "Enable Movement infusion" : "Disable Movement infusion"; },
        when: () => Boolean(pipe() && pipe().cameraOff && pipe().setCameraOff && pipe().modulesById?.().conditioning_shot_camera),
        run: async () => { const on = !pipe().cameraOff(); await pipe().setCameraOff(on); say(on ? "Movement infusion disabled" : "Movement infusion enabled again"); } }),
      offer(app, { id: "freeze-learning", optIn: true, hint: "Ratings are kept but teach nothing until you resume.", icon: "snowflake", get label() { return frozen() ? "Resume learning" : "Freeze learning"; },
        when: () => Boolean(pipe() && pipe().setModuleValue && pipe().modulesById?.().taste),
        run: async () => { const now = !frozen(); await pipe().setModuleValue("taste", "freeze", now); say(now ? "Learning frozen: ratings are kept but teach nothing, no exploring" : "Learning resumed"); } }),
      offer(app, { id: "quick-ab", optIn: true, hint: "Makes the picked scene again with every enhancement off and the same seed, and shows both clips side by side. Watermark, look and file format stay as they are.", label: "Quick A/B", icon: "shuffle",
        when: () => Boolean(app.runner && app.runner.quickAB && pipe() && pipe().plainRun),
        run: () => app.runner.quickAB() }),
      offer(app, { id: "clear-refs", optIn: true, hint: "Takes the reference pictures off every scene. The files stay in the media bin.", label: "Clear references", icon: "eraser",
        when: () => Boolean(p() && p().project && allReferences(p().project).size),
        run: async () => { p().edit(clearReferences); say("References cleared for every scene"); } }),
      offer(app, { id: "fix-seed", optIn: true, hint: "Keeps the Seed of the Sampler window for every Generate, or goes back to a new one each time.", icon: "dice", get label() { return p().pref("random_seed", true) === false ? "Fresh seed each run" : "Fix the seed"; },
        when: () => Boolean(p() && p().pref),
        run: () => { const fix = p().pref("random_seed", true) !== false; p().setPref("random_seed", !fix); say(fix ? "Seed fixed: the Seed in the Sampler window is used" : "A fresh seed on every Generate"); } }),
    ];
    const onDown = (e) => {
      if (e.button !== 1 || wheel || app.dom.modalOpen()) return;       // nothing behind a dialog; a floating window is worked beside
      e.preventDefault();
      const prefs = readPrefs(app), on = (a) => prefs.enabled ? prefs.enabled.includes(a.id) : !a.optIn;
      const items = (app.actions || []).filter((a) => on(a) && (!a.when || a.when())).slice(0, 12).map((a) => ({ id: a.id, label: a.label, icon: a.icon }));
      if (!items.length) return;
      const shared = { items, onClose: () => { wheel = null; },
        onPick: (item) => { const a = (app.actions || []).find((x) => x.id === item.id); if (a) Promise.resolve().then(() => a.run()).catch((err) => c.toast.warn({ text: err.message })); } };
      wheel = prefs.shape === "half" ? c.wheel.half({ ...shared, edge: prefs.side, at: e.clientY }) : c.wheel.picker({ ...shared, x: e.clientX, y: e.clientY });
    };
    app.editorSettings.push(() => {
      const page = c.region.stack({ gap: "sm" });
      const draw = () => {
        const prefs = readPrefs(app), set = (patch) => { writePrefs(app, { ...readPrefs(app), ...patch }); if (patch.shape) draw(); };
        const offered = (app.actions || []).map((a) => ({ value: a.id, label: a.label, icon: a.icon, hint: a.hint }));
        let list;
        page.set([c.label.section({ text: "Picker wheel" }),
          c.hint.default({ text: "Hold the middle mouse button anywhere, flick toward an action and let go. The wheel shows the icons below, and its middle names the one you point at. Up to 12 actions fit." }),
          c.inset.group({ rows: [
            c.settingsRow.default({ label: "Shape", hint: "Full opens around the pointer, half opens from one side of the window.", control: c.select.md({ label: "Shape", value: prefs.shape, onChange: (v) => set({ shape: v }), options: [{ value: "full", label: "Full wheel" }, { value: "half", label: "Half wheel" }] }) }),
            c.settingsRow.default({ under: true, label: "A half wheel opens", hint: "The side of the window the half wheel comes from.", control: c.select.md({ label: "A half wheel opens", disabled: prefs.shape !== "half", value: prefs.side, onChange: (v) => set({ side: v }), options: [{ value: "left", label: "On the left" }, { value: "right", label: "On the right" }] }) }),
          ] }),
          list = c.checklist.default({ label: "On the wheel", items: offered, values: prefs.enabled || (app.actions || []).filter((a) => !a.optIn).map((a) => a.id), onChange: (v) => {
            if (v.length <= 12) return set({ enabled: v });
            c.toast.info({ text: "The wheel holds 12 actions: take one off first." });
            const now = readPrefs(app).enabled || (app.actions || []).filter((a) => !a.optIn).map((a) => a.id);
            list.setValue(now);          // only the ticks go back: a new list would jump to its top
          } })]);
      };
      draw();
      return page;
    });
    const offDown = app.dom.onPage("mousedown", onDown, true);
    return () => { offDown(); if (wheel) wheel.close && wheel.close(); offs.concat(toggles).forEach((f) => f()); };
  },
};
