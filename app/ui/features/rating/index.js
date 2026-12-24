// "Scene N · Rate…": say how a render turned out. FunUI's taste learns from it on the next Generate.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { genUnitId, isGenerative, orderedScenes, sceneNo, unitRoot } from "../../shell/scenes.js";
import { addComment, learnClock } from "../composer/chat.js";
import { needsKey } from "../../shell/rating_keys.js";
import { ASPECTS, detailedRating, faultsOf, CHOICES, FORGET, nameOf, tasteOf } from "./choices.js";

/** What to say when a rating taught nothing, or "" when it did. The run captured nothing, a learner is on and no key is
 *  set: both are said. Any other reason is the server's own. */
export function notTaught(r, ps) {
  if (!(r && r.why)) return "";
  const enhancer = (ps.slots && ps.slots() || []).find((slot) => slot.node === "FunUIEnhancePrompt");
  const enhancerInputs = (enhancer && enhancer.inputs) || {};
  if (enhancerInputs.enabled && enhancerInputs.to_chat && enhancerInputs.pass_rating) return "";
  const taste = ps.modulesById && ps.modulesById().taste;
  const keyless = r.reason === "nothing" && taste && needsKey(ps) && !String((ps.currentValues().taste || {}).key || "").trim();
  // two facts, both true, not a claimed cause: the key on screen now may not be the one the run had
  return keyless ? "Taste not taught: this run captured nothing, and no Taste key is set. Ratings teach only under a key: name one in Settings ▸ Models & Pipeline, under System ▸ Taste key." : `Taste not taught: ${r.why}.`;
}

/** The project's scenes as menu entries, numbered as the timeline numbers them. */
export const sceneItems = (open) => (open ? orderedScenes(open) : []).map((s, i) => ({ id: s.id, label: `Scene ${i + 1}`, hint: (s.text || "").slice(0, 24) }));

function detailedForm(previous, scene, target, app) {
  const locate = c.button.sm({ label: "Mark details…", onClick: async () => {
    const { mark } = await import("./mark.js");
    await mark(scene, target, faults.adherence, app);
  } });
  const faults = faultsOf(previous) || {};
  const rows = Object.entries(ASPECTS).map(([axis, { label, issues }]) =>
    c.settingsRow.default({ label, control: c.select.md({ label, value: faults[axis] || "good",
      options: [{ value: "good", label: "Good" }, ...Object.entries(issues).map(([value, label]) => ({ value, label }))],
      onChange: (value) => {
        faults[axis] = value;
        if (axis === "adherence") locate.node.hidden = value === "good";
      } }) }));
  locate.node.hidden = !faults.adherence;
  let finish;
  const result = new Promise((resolve) => { finish = resolve; });
  const win = c.modal.generic({ title: "Rate by aspect", size: "md",
    onClose: (reason) => finish(reason === "save" ? detailedRating(faults) : null),
    subtitle: "Choose what went wrong. Everything left on Good counts as a positive rating.",
    body: c.region.stack({ gap: "sm", children: [c.inset.group({ rows }), locate] }), actions: [
      c.button.md({ label: "Cancel", tone: "ghost", onClick: () => win.close(null) }),
      c.button.md({ label: "Save rating", tone: "primary", onClick: () => win.close("save") }),
    ] });
  return result;
}

export default {
  id: "rating",
  mount: "timeline.actions",
  needs: ["project", "api", "selection", "pipeline"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host);
    const target = () => {                                  // the picked clip's generation unit, when it has a render to talk about
      const open = p.project, sc = open && open.scenes.find((s) => s.id === sel.focus);
      if (!sc || !isGenerative(sc)) return null;
      const root = unitRoot(open, genUnitId(sc));
      const render = root && (open.scene_renders || {})[root.id];
      return render && render.media ? { root, render, no: open.scenes.indexOf(sc) + 1 } : null;
    };
    const rate = async (value, marks) => {
      const t = target();
      if (!t) return;
      // What was rated and when: the prompt that made the render (the scene's text, for a render that did not keep it); when, for a run of dislikes.
      p.edit((pr) => { const s = pr.scenes.find((x) => x.id === t.root.id); if (s) { s.rating = value; s.rated = nameOf(value) ? { text: t.render.text ?? s.text ?? "", at: Date.now() } : {}; } return s; });
      const taste = tasteOf(value);
      if (!t.render.promptId || taste === null) return;      // no run to pair it with, or a word that teaches nothing: it stays a label
      const body = taste === "clear" ? { rating: null, axis: null } : taste;
      try {
        const r = await app.api.rateTaste(t.render.promptId, body.rating, body.axis, body.faults, ...(marks ? [marks] : []));
        const text = notTaught(r, app.pipeline);
        if (text) c.toast.warn({ text });
        else if (body.faults?.adherence) {
          const saved = r?.saved_marks;
          if (saved?.words || saved?.region) {
            const parts = [saved.words && (saved.words === 1 ? "1 word" : saved.words + " words"),
              saved.region && "1 region"].filter(Boolean);
            c.toast.good({ text: "Attention steering saved " + parts.join(" and ") + "." });
          } else if (marks?.words || marks?.cell != null) {
            c.toast.warn({ text: "The scene was rated, but attention steering did not confirm saving the marks." });
          } else if (marks?.clear && saved) c.toast.info({ text: "Steering marks cleared." });
        }
      } catch (err) { c.toast.warn({ text: "Rating saved to the scene, but learning failed. " + err.message }); }
      try {
        if (app.api.rateShotCamera) {
          await app.api.rateShotCamera(t.render.promptId, body.rating, body.axis, body.faults);
        }
      } catch (err) {
        if (app.pipeline.activeModules?.().some((m) => m.id === "conditioning_shot_camera")) {
          c.toast.warn({ text: "Movement infusion could not update this rating. " + err.message });
        }
      }
    };
    const slotOf = () => (app.pipeline.slots() || []).find((x) => x.node === "FunUIEnhancePrompt");
    /** A comment on the enhancer's last rewrite, asked for in a window (the same as the Chat tab's). */
    const askComment = async (title, label, placeholder, promptId) => {
      const text = await c.modal.prompt({ title, label, placeholder, confirmLabel: "Send" }).result;
      if (!text || !text.trim()) return;
      const runs = await Promise.resolve().then(() => app.api.enhancerRuns()).then((r) => { learnClock(r); return r.runs || []; }, () => []);
      const last = runs[runs.length - 1] || null;
      const sent = () => c.toast.good({ text: "Comment sent: the next Generate rewrites with it. It stands in the Chat tab of Composer, where you can remove it." });
      if (promptId === undefined) { if (addComment(app, text, last)) sent(); return; }
      // A reason for a dislike belongs to the clip that was rated, which need not be the last one made.
      const own = runs.filter((r) => r.prompt_id === promptId).pop() || null;
      if (addComment(app, text, own === last ? last : null, own)) sent();
    };
    /** Right after a dislike, when the person switched it on: ask what was wrong, and the answer is feedback for the next rewrite. */
    const askWhy = (value, promptId) => {
      const taste = tasteOf(value), slot = slotOf();
      if (!(taste && taste.rating === "disliked") || app.project.pref("enhance_ask_dislike", false) !== true || !(slot && (slot.inputs || {}).enabled && (slot.inputs || {}).to_chat)) return;
      askComment("What was wrong with it?", "The next Generate rewrites again with this applied", "e.g. the dog should run toward the camera", promptId ?? null);
    };
    // Rating only matters when something learns from it: a learning module that is on, or the enhancer passing ratings on.
    const rated = () => {
      const ps = app.pipeline, values = ps.currentValues ? ps.currentValues() : {};
      const learner = (ps.activeModules ? ps.activeModules() : []).some((m) => m.learns && (!("enabled" in (m.settings || {})) || (values[m.id] || {}).enabled) && ps.useful(m));
      const slot = slotOf();
      return learner || Boolean(slot && (slot.inputs || {}).enabled && (slot.inputs || {}).to_chat && (slot.inputs || {}).pass_rating);
    };
    const draw = () => {
      const t = target(), open = p.project, focus = open ? sceneNo(open, sel.focus) : 0;
      if (!t) return put();
      const picker = c.button.sm({ label: `Scene ${focus} ▾`, tone: "ghost", title: "Pick another scene: the same as picking its clip on the timeline", onClick: () => {
        const items = sceneItems(p.project);
        c.menu.dropdown({ anchor: picker, items, onPick: (id) => sel.pick(id) });
      } });
      const issues = faultsOf(t.root.rating);
      const now = issues && Object.keys(issues).length > 1 ? `${Object.keys(issues).length} issues` : nameOf(t.root.rating);
      const button = c.button.sm({ icon: now ? undefined : "star", label: now ? `★ ${now}` : "Rate scene…", tone: now ? "neutral" : "ghost", title: "Rate this scene's render: features that learn from ratings use it on the next generation",
        onClick: async () => {
          const items = [
            ...CHOICES.map((o) => ({ id: o.value, label: o.label, hint: o.hint })),
            { id: "details", label: "Rate by aspect", hint: "Motion, composition, visual quality, prompt adherence and variability" },
            { id: FORGET, label: "Forget my rating", hint: "Clear this clip’s feedback." },
          ];
          let pick = await c.modal.choice({ title: "How did it turn out?", items }).result;
          const marks = {};
          if (pick === "details") pick = await detailedForm(t.root.rating, t, marks, app);
          const current = target();
          if (pick && current?.render.promptId === t.render.promptId && current?.root.id === t.root.id) {
            await rate(pick, Object.keys(marks).length ? marks : undefined);
            askWhy(pick, t.render.promptId);
          } else if (pick) c.toast.warn({ text: "Not rated: this scene got a new render while the window was open. Rate it again." });
        } });
      const comment = c.button.sm({ label: "Comment…", tone: "ghost", title: "Comment on the enhancer's last rewrite: the same as a comment in the Chat tab",
        onClick: () => askComment("Comment on the last rewrite", "The next Generate rewrites again with this applied", "e.g. warmer light, no rain") });
      const slot = slotOf(), commenting = Boolean(slot && (slot.inputs || {}).enabled && (slot.inputs || {}).to_chat && (slot.inputs || {}).comment_button);      // only while the enhancer is on, keeps a conversation and has it switched on
      put(...(rated() ? [picker.node, button.node] : []), ...(commenting ? [comment.node] : []));
    };
    draw();
    const offApp = app.on(draw), offPipe = app.pipeline.subscribe ? app.pipeline.subscribe(draw) : null;      // a module or enhancer switch changes what shows here
    return () => { if (typeof offApp === "function") offApp(); if (typeof offPipe === "function") offPipe(); };
  },
};
