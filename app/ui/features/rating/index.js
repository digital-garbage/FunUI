// "Scene N · Rate…": say how a render turned out. The rating is saved and learned from at once; the next Generate uses it.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { ownRuns } from "../../shell/chatkit.js";
import { sceneNo } from "../../shell/scenes.js";
import { clipById } from "../../shell/clips.js";
import { takeOfClip } from "../../shell/takes.js";
import { shownVideo } from "../../shell/selection.js";
import { addComment, learnClock } from "../composer/chat.js";
import { ASPECTS, detailedRating, faultsOf, CHOICES, FORGET, hintFor, nameOf, tasteOf } from "./choices.js";

/** What to say when a rating taught nothing, or "" when it did. The reason is the server's own. */
export function notTaught(r, ps) {
  if (!(r && r.why)) return "";
  const enhancer = (ps.slots && ps.slots() || []).find((slot) => slot.node === "FunUIEnhancePrompt");
  const enhancerInputs = (enhancer && enhancer.inputs) || {};
  if (enhancerInputs.enabled && enhancerInputs.to_chat && enhancerInputs.pass_rating) return "";
  return `Taste not taught: ${r.why}.`;
}

/** The project's scenes as menu entries, numbered as the timeline numbers them. */
export const sceneItems = (open) => (open ? open.scenes || [] : []).map((s, i) => ({ id: s.id, label: `Scene ${i + 1}`, hint: (s.text || "").slice(0, 24) }));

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
    // What is rated: the take the picked video plays, else the picked scene's current one, when it has one to talk about. `root`: the scene (its
    // text and prefix), `held(project)`: where the rating stands, there and after another take was put on.
    const target = () => {
      const open = p.project, video = open && shownVideo(app);
      const of = (pr) => { if (video) return takeOfClip(pr, clipById(pr, video.id)); const sc = pr.scenes.find((s) => s.id === sel.focus), r = sc && (pr.scene_renders || {})[sc.id]; return r && r.media ? { scene: sc, holder: sc, render: r } : null; };
      const now = open && of(open);
      return now ? { root: now.scene || { id: video.scene_id, text: now.render.text || "" }, rating: now.holder.rating, render: now.render, no: now.scene ? sceneNo(open, now.scene.id) : 0, held: (pr) => (of(pr) || {}).holder } : null;
    };
    const rate = async (value, marks) => {
      const t = target();
      if (!t) return;
      // What was rated and when: the prompt that made the render (the scene's text, for a render that did not keep it); when, for a run of dislikes.
      p.edit((pr) => { const s = t.held(pr); if (s) { s.rating = value; s.rated = nameOf(value) ? { text: t.render.text ?? t.root.text ?? "", at: Date.now() } : {}; } return s; });
      p.flush?.();              // on disk now, not at the next autosave: a restart right after must not lose it
      const taste = tasteOf(value);
      if (!t.render.promptId || taste === null) return;      // no run to pair it with, or a word that teaches nothing: it stays a label
      const body = taste === "clear" ? { rating: null, axis: null } : taste;
      try {
        const r = await app.api.rateTaste(t.render.promptId, body.rating, body.axis, body.faults, ...(body.grade ? [undefined, body.grade] : marks ? [marks] : []));
        const text = taste === "clear" ? "" : notTaught(r, app.pipeline);        // forgetting taught nothing by intent
        if (text) c.toast.warn({ text });
        else if (body.faults?.adherence) {
          const saved = r?.saved_marks;
          if (saved?.words || saved?.region) {
            const parts = [saved.words && (saved.words === 1 ? "1 word" : saved.words + " words"),
              saved.region && "1 region"].filter(Boolean);
            c.toast.good({ text: "Marks saved: " + parts.join(" and ") + "." });
          } else if (marks?.words || marks?.cell != null) {
            c.toast.warn({ text: "The scene was rated, but the marks were not saved: neither Attention steering nor Ideas learns from this clip." });
          } else if (marks?.clear && saved) c.toast.info({ text: "Marks cleared." });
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
      const runs = await Promise.resolve().then(() => app.api.enhancerRuns()).then((r) => { learnClock(r); return ownRuns(r.runs, app.project.project); }, () => []);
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
      const t = target();
      if (!t) return put();
      const picker = c.button.sm({ label: t.no ? `Scene ${t.no} ▾` : "Video ▾", tone: "ghost", title: "Pick another scene: the same as picking it on the timeline", onClick: () => {
        const items = sceneItems(p.project);
        c.menu.dropdown({ anchor: picker, items, onPick: (id) => sel.pick(id) });
      } });
      const issues = faultsOf(t.rating);
      const now = issues && Object.keys(issues).length > 1 ? `${Object.keys(issues).length} issues` : nameOf(t.rating);
      const button = c.button.sm({ icon: now ? undefined : "star", label: now ? `★ ${now.split(" - ")[0]}` : "Rate scene…", minChars: 12, tone: now ? "neutral" : "ghost", title: `${now ? `Rated: ${now}. ` : ""}Rate this video, now or later. The rating is saved and learned from right away`,
        onClick: async () => {
          const family = (app.pipeline.slots() || []).find((x) => x.node === "FunUI Model")?.inputs?.family;
          const items = [
            ...CHOICES.map((o) => ({ id: o.value, label: o.label, hint: hintFor(o, family) })),
            { id: "details", label: "Rate by aspect", hint: "Motion, composition, visual quality, prompt adherence and variability" },
            { id: FORGET, label: "Forget my rating", hint: "Clear this clip’s feedback." },
          ];
          let pick = await c.modal.choice({ title: "How did it turn out?", items, fold: true }).result;
          const marks = {};
          if (pick === "details") pick = await detailedForm((target() || t).rating, t, marks, app);
          const current = target();
          if (pick && current?.render.promptId === t.render.promptId && current?.root.id === t.root.id) {
            await rate(pick, Object.keys(marks).length ? marks : undefined);
            askWhy(pick, t.render.promptId);
          } else if (pick) c.toast.warn({ text: "Not rated: this scene got a new video while the window was open. Rate it again." });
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
