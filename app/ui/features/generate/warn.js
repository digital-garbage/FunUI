// The warnings that used to be buttons beside Generate: the pipeline has nowhere to put the scene text; a learning feature is on with no Taste key;
// this torch build runs int8 models slowly. Each is an entry of the corner card while it holds.
import { composer as c } from "../../composer/composer.js";

const dismissed = new Set();       // closed by hand, until the condition goes away and comes back

/** A warning: an entry of the corner card while `hidden` is false. */
function warning(id, label, title, onClick, actionLabel = "Open") {
  let hidden = true, text = title, entry = null;
  const show = () => {
    if (hidden || dismissed.has(id)) { if (entry) { entry.remove(); entry = null; } return; }
    const action = onClick ? c.button.sm({ label: actionLabel, tone: "ghost", onClick }) : null;
    if (entry) entry.update({ tone: "warn", title: label, text, action });
    else entry = c.notice.post({ id: `warn-${id}`, tone: "warn", title: label, text, action, onClose: (byPerson) => { entry = null; if (byPerson) dismissed.add(id); } });
  };
  return {
    get hidden() { return hidden; },
    set hidden(v) { const next = Boolean(v); if (next) dismissed.delete(id); hidden = next; show(); },
    get title() { return text; },
    set title(v) { text = v; if (entry) show(); },
    destroy() { hidden = true; show(); },
  };
}

export default {
  id: "generate-warn",
  mount: "timeline.toolbar.end",
  needs: ["pipeline"],
  setup({ host, app }) {
    // Each warning is an entry of the corner card while its condition holds: closed by hand it stays closed until the condition
    // goes away and comes back. `hidden` and `title` are what the checks below set, as they did on the old buttons.
    const chip = warning("prompt", "Nothing encodes your prompt", "This pipeline has no prompt input: the scene text is not sent.");
    const plain = warning("plain", "Enhancements off", "Disable all enhancements is on: runs use the plain pipeline. Switch it off in Settings ▸ Modules.", () => app.openSettings?.("modules"));
    const keyless = warning("keyless", "No Taste key", "A feature that learns from ratings is on, but no Taste key is set: ratings teach nothing. Name one in Settings ▸ Engine ▸ System.", () => app.openSettings?.("engine"));
    // Two sparse attentions at once: the pipeline's own SLA and a native Model Sparse Attention node. Both run on
    // every block; the native one's dense fall-throughs print their own log lines, and nothing else says it is there.
    const twice = warning("twice", "Two sparse attentions", "SLA and another sparse attention feature are both in this pipeline. Both sparsify attention; remove one.");
    // A torch build that halves int8 speed on this GPU (cu12x on Blackwell). Asked once: the build cannot change while ComfyUI runs.
    const slow = warning("slow", "Slow torch for int8", "", () => app.maintenance?.cuda13(slow.title), "Fix");
    // Shot camera runs without spaCy, but aims its moves with plain word rules.
    const rough = warning("rough", "Camera targets rougher", "spaCy is off, so camera moves aim less well. Switch on Automatic camera and focus in Settings ▸ Modules.", () => app.openSettings?.("modules"));
    // PTD runs its own four to eight hops and was trained without these: SLA, and any other enhancement that is on.
    const ptd = warning("ptd", "PTD with other features", "", () => app.openSettings?.("engine"));
    // Few-step and Two stages together: the schedule is cut by the Two stages settings, not the one the adapter was trained for.
    const mixed = warning("mixed", "Few-step with Two stages", "With Two stages the schedule is cut by your Two stages settings: the adapter's steps are split between the small and the full size. That is not the schedule the adapter was trained for.");
    // The connected backend runs other code than this app. Never moved on its own: a click asks, then moves it once.
    const other = warning("other", "Backend on other code", "", () => app.maintenance?.alignBackend(other.title), "Update");
    // Asked until the backend answers: a page opened before the backend was up (or while it was busy) asked once, got nothing and never asked again,
    // so the warning only showed after a reload hours later. A backend that answers "fine" ends the asking.
    let gone = false, retry = null, wait = 5000;
    const askBuild = () => {
      Promise.resolve().then(() => app.api?.torchBuild?.()).then((r) => {
        if (r && typeof r === "object" && "slow_int8" in r) { if (r.slow_int8) { slow.title = r.slow_int8; slow.hidden = false; return; } if (!r.unread) return; }
        throw new Error("no answer");
      }).catch(() => {
        if (gone || !app.api?.torchBuild) return;
        retry = setTimeout(askBuild, wait);
        if (retry && retry.unref) retry.unref();
        wait = Math.min(wait * 2, 120000);
      });       // unknown build: the loader still says it in the log when an int8 model loads
    };
    askBuild();
    const askCode = () => {
      Promise.resolve().then(() => app.api?.gitBackend?.()).then((r) => {
        if (gone) return;
        other.hidden = !(r && r.behind);
        if (r && r.behind) other.title = r.say || "The backend runs other code than this app.";
      }).catch(() => {});                                   // no answer: say nothing
    };
    askCode();
    const codeTimer = setInterval(askCode, 30000);          // the backend may connect after the page opened, or be switched by hand
    if (codeTimer && codeTimer.unref) codeTimer.unref();
    const draw = (slots) => { chip.hidden = !(slots && !slots.some((s) => (s.roles || []).some((r) => r.at === "generation.prompt"))); };
    const drawTwice = (slots) => {
      const native = (slots || []).some((s) => /SparseAttention/.test(String(s.node || "")));
      const sla = (slots || []).some((s) => (s.inputs || {}).sla === true);
      twice.hidden = !(native && sla);
    };
    const drawPlain = () => {
      const ps = app.pipeline, taste = ps.modulesById?.().taste;
      plain.hidden = !ps.allOff?.();
      keyless.hidden = !(taste && ps.activeModules().includes(taste) && ps.useful(taste) && !String((ps.currentValues().taste || {}).key || "").trim());
    };
    const drawMixed = () => {
      const ps = app.pipeline, values = ps.currentValues(), by = ps.modulesById?.() || {}, on = (id) => by[id] && !ps.allOff?.() && ps.activeModules().includes(by[id]) && (values[id] || {}).enabled === true;
      mixed.hidden = !(on("few_step") && on("two_stage"));
    };
    const drawPtd = () => {
      const ps = app.pipeline, values = ps.currentValues(), mod = ps.modulesById?.().few_step;
      if (!mod || ps.allOff?.() || !ps.activeModules().includes(mod) || (values.few_step || {}).enabled !== true || (values.few_step || {}).mode !== "ptd") { ptd.hidden = true; return; }
      const others = ps.activeModules().filter((m) => m.id !== "few_step" && (values[m.id] || {}).enabled === true && ps.useful(m)).map((m) => m.title || m.id);
      if ((ps.slots() || []).some((s) => (s.inputs || {}).sla === true)) others.unshift("SLA attention");
      ptd.hidden = !others.length;
      ptd.title = `PTD was trained without these, and they can spoil its pictures: ${others.join(", ")}. Switch them off if the result looks wrong.`;
    };
    let asking = 0;
    const drawRough = () => {
      const ps = app.pipeline, cam = ps.modulesById?.().conditioning_shot_camera, ask = ++asking;
      if (!cam || !ps.activeModules().includes(cam) || ps.allOff?.()) { rough.hidden = true; return; }
      Promise.resolve().then(() => app.api?.addons?.()).then((all) => {
        if (ask === asking) rough.hidden = !all || all.some((a) => a.id === "camera" && a.state === "installed");
      }).catch(() => {});                                   // no add-on list: say nothing
    };
    drawPlain();
    drawPtd();
    drawMixed();
    drawRough();
    draw(app.pipeline.slots());
    drawTwice(app.pipeline.slots());
    const off = app.pipeline.subscribe ? app.pipeline.subscribe(() => { draw(app.pipeline.slots()); drawTwice(app.pipeline.slots()); drawPlain(); drawPtd(); drawMixed(); drawRough(); }) : undefined;
    return () => { [chip, plain, keyless, twice, slow, rough, ptd, mixed, other].forEach((w) => w.destroy()); gone = true; clearTimeout(retry); clearInterval(codeTimer); if (typeof off === "function") off(); };
  },
};
