// The helper: ask the model to act on the project. It sees a sheet of the scenes and proposes changes; each one is a card with Allow and
// Disallow, and an allowed change is made here, in the open project (so it can be undone like any other edit).
import { composer as c } from "../../composer/composer.js";
import { effFps, effFrames, genUnitId, isVideoClip, orderedScenes, ownerOf, planSeconds, sceneNo, snapFrames } from "../../shell/scenes.js";
import { familyOf, gridOf } from "../../shell/frame_grid.js";
import { addScene, split } from "../../shell/edits.js";
import { applyStory, applyUnsplitStory, shownStory, storyRoots } from "../../shell/story.js";
import { MAX_REFERENCES, sceneReferences } from "../../shell/reference_wiring.js";
import { dropEnd, engineOf, rulesOf, scrollParent } from "../../shell/chatkit.js";
import { askEdit, RULE_LABELS } from "../../shell/editrequest.js";
import { watched } from "./revert.js";

const NODE = "FunUIEnhancePrompt";
const ruleName = (field) => RULE_LABELS[field] || field;
const PHRASES = ["Pondering", "Mulling it over", "Reading the project", "Weighing the options", "Working it out", "Sketching a plan", "Thinking it through", "Checking the scenes"];
const DOING = { read_prompt: "Reading prompts", edit_prompt: "Editing prompts", find_shortcuts: "Finding shortcuts", save_shortcut: "Editing shortcuts", edit_shortcuts: "Editing shortcuts", remove_shortcut: "Editing shortcuts",
  find_settings: "Finding a setting", change_many: "Changing several things", set_setting: "Changing a setting", find_node_inputs: "Finding a pipeline input", set_node_inputs: "Changing the pipeline",
  edit_scene: "Editing a scene", add_scene: "Adding a scene", copy_reference: "Copying references", share_reference: "Sharing references", set_clip_length: "Setting the clip length", set_story: "Rewriting the global prompt",
  cut_scene: "Cutting a scene", set_cut_words: "Setting the cut words", set_project_text: "Editing project text", set_variable: "Editing variables", remove_variable: "Editing variables", run_action: "Running an action",
  plan: "Writing the checklist", read_chat_log: "Reading the chat log", check_item: "Checking the list" };
/** The change lines of one turn with the shortcut ones added up ("Changed 20 shortcuts", "Changed 1 shortcut", ... become one "Changed 33 shortcuts"). */
export const tally = (lines) => tallied(lines).map((x) => x.text);

/** The same with where each line comes from: [{ text, from: [indices into `lines`] }]. */
export function tallied(lines) {
  const out = [];
  let sum = 0, all = null;
  lines.forEach((l, i) => {
    const m = /^Changed (\d+) shortcuts?$/.exec(l);
    if (!m) { out.push({ text: l, from: [i] }); return; }
    sum += Number(m[1]);
    if (!all) out.push(all = { text: "", from: [] });
    all.from.push(i);
  });
  if (all) all.text = `Changed ${sum} shortcut${sum === 1 ? "" : "s"}`;
  return out;
}

const MARK = { done: "✓", skipped: "✕", open: "○" };
const log = new Map();      // project id -> [{ you, reply, status, done }]: what the helper and the person said; finished turns are also kept in this browser, so a refresh does not lose them
const PAINT_MS = 120, KEEP = 30, LOGKEY = (id) => `funui_helper_log:${id}`;
const cut = (v, n) => (typeof v === "string" ? v.slice(0, n) : "");
function saved(id) {
  try {
    const list = JSON.parse(localStorage.getItem(LOGKEY(id)) || "[]");
    return (Array.isArray(list) ? list : []).filter((x) => x && typeof x.you === "string").map((x) => ({ you: x.you, thinking: cut(x.thinking, 20000), live: "", reply: cut(x.reply, 20000), status: cut(x.status, 300), done: (Array.isArray(x.done) ? x.done : []).slice(0, 80).map((l) => cut(l, 500)).filter(Boolean), plan: Array.isArray(x.plan) ? x.plan.slice(0, 60).map((i) => ({ text: cut(i && i.text, 300), state: cut(i && i.state, 10), note: cut(i && i.note, 200) })) : null, t0: Number(x.t0) || 0, t1: Number(x.t1) || 1, open: false, seed: Number(x.seed) || 0, stopped: false, abort: new AbortController() }));
  } catch { return []; }          // storage blocked: the history lasts until the page is closed
}
function remember(id, list) {
  try {
    if (!list.length) localStorage.removeItem(LOGKEY(id));
    else localStorage.setItem(LOGKEY(id), JSON.stringify(list.filter((t) => t.t1).slice(-KEEP).map((t) => ({ you: t.you, thinking: t.thinking, reply: t.reply, status: t.status, done: t.done, plan: t.plan || null, t0: t.t0, t1: t.t1, seed: t.seed }))));
  } catch { /* lasts until the page is closed */ }
}
/** Every conversation kept in this browser: how many, and their size. */
export function keptTalks() {
  try {
    const keys = Object.keys(localStorage).filter((k) => k.startsWith(LOGKEY("")));
    return { ids: keys.map((k) => k.slice(LOGKEY("").length)), size: keys.reduce((n, k) => n + (localStorage.getItem(k) || "").length, 0) };
  } catch { return { ids: [], size: 0 }; }
}
/** Forgets all of them, here and on the backend, as Clear in the Helper does for one project. */
export async function forgetTalks(app) {
  if (helperState.working > 0) throw new Error("The Helper is working right now. Wait until it is finished, or stop it, and delete then.");
  const ids = [...new Set([...keptTalks().ids, ...log.keys()])];
  for (const id of ids) { if (log.has(id)) log.set(id, []); remember(id, []); }
  repaint.forEach((paint) => paint());
  if (app.api.enhancerChatClear) await Promise.all(ids.map((id) => app.api.enhancerChatClear(`helper:${id}`))).catch((err) => { throw new Error(`Deleted here. The backend did not forget the conversations: ${err.message}`); });
}
const repaint = new Set();      // the open Helper window draws itself again
let draft = "";
/** What the Helper is doing, for whoever shows it while its window is closed (the button, the tab title): turns still working, questions waiting for Allow. */
export const helperState = {
  working: 0, waiting: 0, subs: new Set(),
  set(next) { Object.assign(this, next); this.subs.forEach((f) => { try { f(this); } catch { /* one listener must not stop the rest */ } }); },
  on(fn) { this.subs.add(fn); return () => this.subs.delete(fn); },
};
const waited = async (question) => {
  helperState.set({ waiting: helperState.waiting + 1 });
  try { return await question; } finally { helperState.set({ waiting: Math.max(0, helperState.waiting - 1) }); }
};
const watchers = new Map();     // project id -> windows that wait for a running turn to end (a window closed and opened again while the helper works)

/** The pictures a scene works from, as ids the model can compare: ", references: ab12 cd34, aspect source: ef56". */
const short = (id) => String(id);
const refsOf = (s, fixed) => { const ids = sceneReferences(s, fixed).ids; return `${ids.length ? `, references: ${ids.map((id) => (id in (fixed || {}) ? `${short(id)} (pinned to every scene)` : short(id))).join(" ")}` : ", no references"}${s.first_frame ? `, first frame: ${short(s.first_frame)}` : ""}${s.last_frame ? `, last frame: ${short(s.last_frame)}` : ""}${(s.guide_frames || []).length ? `, guide frames: ${s.guide_frames.map((g) => `${short(g.media)} at ${g.at}s`).join(" ")}` : ""}${s.source_image ? `, aspect source: ${short(s.source_image)}` : ""}`; };

/** The modules whose settings the helper can reach, one line (the settings themselves come from find_settings). */
const modulesLine = (ps) => { const seen = new Set(catalogOf(ps).map((x) => x.title)); return seen.size ? `\nModules with settings: ${[...seen].join(", ")}.` : ""; };
const actionsLine = (app) => {
  const list = (app.actions || []).filter((x) => !x.when || x.when()), phase = app.generate && app.generate.state ? app.generate.state().phase : "";
  return (list.length ? `\nActions you can run (run_action): ${list.map((x) => `${x.id} = ${x.label}`).join("; ")}.` : "") + (phase ? `\nGeneration right now: ${phase}.` : "");
};

/** Whether the picked model reads a negative prompt: the same question the Project tab asks before it shows the box. */
const offersNegative = (ps) => ((ps && ps.slots && ps.slots()) || []).some((s) => (s.roles || []).some((r) => r.at === "project.negative"));

/** The project as the model reads it: one line per scene, numbered from 1, with its length and prompt. */
export function sheetOf(project, negative = true) {
  if (!project) return "";
  const fps = Number(project.frame_rate) || 25, scenes = orderedScenes(project), units = scenes.map(genUnitId), lines = scenes.map((s, i) => isVideoClip(s) ? `Scene ${i + 1} (${planSeconds(s, project).toFixed(2)} s${s.excluded ? ", left out" : ""}): a video clip from the media bin. It has no prompt, and its length is set on the timeline.` : `Scene ${i + 1} (${(effFrames(s, project) / effFps(s, project)).toFixed(2)} s${s.excluded ? ", left out" : ""}${refsOf(ownerOf(project, s), project.fixed_references)}${typeof s.anchor === "string" ? `, own prefix: ${s.anchor.trim() || "(none)"}` : ""}${units.filter((u) => u === units[i]).length > 1 ? `, one clip with scenes ${units.map((u, j) => (u === units[i] ? j + 1 : 0)).filter(Boolean).join(" and ")}` : ""}): ${(s.text || "").trim() || "(empty)"}`);
  const vars = (project.variables || []).filter((v) => v.name).map((v) => `$${v.name} = ${v.value}`);
  return [`Anchor (also called prefix, put in front of every scene prompt): ${(project.anchor || "").trim() || "(empty)"}`, `Postfix (${project.postfix_enabled === false ? "switched off" : "on"}): ${(project.postfix || "").trim() || "(empty)"}`, `Negative prompt: ${negative ? (project.negative || "").trim() || "(empty)" : "(the model in use does not read one)"}`,
    `Variables: ${vars.length ? "" : "(none)"}`, ...vars, `Default clip length: ${((project.num_frames_per_scene || 97) / fps).toFixed(2)} seconds at ${fps} fps.`, ...lines].join("\n");
}

/** Every setting the app has right now, for the model to look up: module, name, kind, limits and the value in force. */
export function catalogOf(ps) {
  if (!ps || !ps.activeModules) return [];
  const values = ps.currentValues();
  return ps.activeModules().flatMap((m) => Object.entries(m.settings || {}).filter(([, spec]) => ["bool", "int", "float", "enum", "text", "multiline", "string"].includes(spec.type) || !spec.type)
    .map(([name, spec]) => ({ module: m.id, title: m.title || m.id, name, label: spec.label || name, type: spec.type || "text", min: spec.min, max: spec.max, options: spec.type === "enum" ? (spec.options || []).map((o) => o.value) : undefined, labels: spec.type === "enum" ? (spec.options || []).map((o) => String(o.label || o.value)) : undefined,
      now: values[m.id] && values[m.id][name] !== undefined ? values[m.id][name] : spec.default, hint: String(spec.hint || "").slice(0, 160) })));
}

/** Every input of every pipeline node that holds a value (not a wire), with its kind, limits, choices and the value in force. */
export async function inputsOf(app) {
  const ps = app.pipeline, slots = (ps && ps.slots && ps.slots()) || [];
  if (!slots.length || !app.api.describeNodes) return [];
  const specs = ((await app.api.describeNodes([...new Set(slots.map((s) => s.node))], false, familyOf(slots)).catch(() => null)) || {}).nodes || {};
  return slots.flatMap((s) => ((specs[s.node] || {}).widgets || []).filter((w) => !Array.isArray((s.inputs || {})[w.name]))
    .map((w) => ({ slot: s.id, node: s.node, group: s.group || "", name: w.name, label: w.name, type: w.type, min: w.min, max: w.max, choices: w.type === "COMBO" ? (w.choices || []).slice(0, 200) : undefined, now: (s.inputs || {})[w.name] ?? w.default })));
}

/** Make an allowed change in the project. -> a short plain line saying what was done (or why not). */
/** The note of a pipeline save that failed, as the text of a change that did not happen ("" when the write went through). save() reports a failure as a note, it does not throw. */
export function saveFailed(ps) {
  const refusal = ((ps && ps.writeRefusals && ps.writeRefusals()) || [])[0];
  if (refusal) return `Not changed: ${refusal}`;
  const bad = ((ps && ps.saveNotes && ps.saveNotes()) || []).find((n) => /^(could not save|nothing in this pipeline accepts)/i.test(String(n)));
  return bad ? `Not changed: ${bad}` : "";
}

/** Whether the text an applied change returned says it did not happen. Each failure text starts with its own words; model-typed text inside a good result never counts. */
export function actionFailed(result) {
  return /^(not done|no such|unknown change|that action is not|that scene cannot|the global prompt was not changed|global prompt not changed|every scene already has|cut words not saved|shortcut not saved|not changed|not saved|changed \d+ of \d+)/i.test(String(result));
}

const NUMBERING = new Set(["add_scene", "cut_scene", "set_story"]);          // the changes after which scenes have other numbers
/** The scenes as the model has to count them from now on, for the answer to a change that moved the numbers. */
const numbering = (project) => `The scenes are numbered like this now: ${orderedScenes(project).map((s, i) => { const t = isVideoClip(s) ? "a video clip" : (ownerOf(project, s).text || "").replace(/\s+/g, " ").trim(); const signs = [...t];          // whole signs: half an emoji is no text the model could read
  return `${i + 1} = ${signs.length > 50 ? `${signs.slice(0, 50).join("")}…` : t || "(empty)"}`; }).join("; ")}.`;

/** How a new Story goes into the scenes: at the cut words, or whole into the first scene when there are none. */
async function storyPlan(api, story) {
  const words = api.storyMarkers ? await Promise.resolve(api.storyMarkers()).then((r) => r && r.markers, () => null) : null;
  return words && !words.length ? { whole: story } : { scenes: (await api.storySplit(story)).scenes };
}
const putStory = (pr, plan, shown) => (plan.scenes ? applyStory(pr, plan.scenes, shown) : applyUnsplitStory(pr, plan.whole));

/** What a card has to tell beside the change itself: the prompt that would be replaced, the scenes that would go. `known`: see applyAction. -> lines */
export async function aboutAction(project, ev, api, known = null) {
  const pr = project.project, a = ev.args || {};
  if (ev.tool === "change_many") return (await Promise.all((a.changes || []).map((x) => aboutAction(project, x, api, known)))).flat();
  if (ev.tool === "edit_scene") {
    const at = sceneAt(pr, known, a.scene), sc = pr.scenes[at];
    if (!sc) return [];
    return [...(sceneNo(pr, sc.id) !== Number(a.scene) ? [`The scenes have moved since: this is scene ${sceneNo(pr, sc.id)} now.`] : []), ...(typeof a.text === "string" && a.text.trim() && !isVideoClip(sc) ? [`The prompt of scene ${sceneNo(pr, sc.id)} now: ${(ownerOf(pr, sc).text || "").trim() || "(empty)"}`] : [])];
  }
  if (ev.tool === "set_story" && api) {
    const plan = await storyPlan(api, String(a.text || "")), copy = JSON.parse(JSON.stringify(pr));
    if (!plan.scenes) return ["There are no cut words, so the whole text becomes the prompt of the first scene. The other scenes stay as they are."];
    putStory(copy, plan, shownStory(pr));
    const left = new Set((copy.scenes || []).map((s) => s.id)), gone = storyRoots(pr).filter((s) => !left.has(s.id)), made = gone.filter((s) => (pr.scene_renders || {})[s.id]).length;
    return gone.length ? [`This removes ${gone.length} scene${gone.length === 1 ? "" : "s"}${made ? `, ${made === gone.length ? "" : `${made} of them `}with the video already made` : ""}: ${gone.map((s) => (s.text || "").trim() || "(empty)").join("; ")}`] : [];
  }
  return [];
}

/** The place in the plan of the scene the model calls number `k`. `known`: the ids in the order the model was told, so a scene moved or removed meanwhile is never mistaken for another. */
const sceneAt = (pr, known, k) => { const id = (known || numbered(pr))[Number(k) - 1]; return (pr.scenes || []).findIndex((s) => s.id === id); };
/** The scenes' ids in the order they are numbered in, which is the timeline's. */
const numbered = (pr) => orderedScenes(pr || {}).map((s) => s.id);

export function applyAction(project, ev, ps, api, app, known = null) {
  if (ev.tool === "change_many") {            // one question, many changes: each is made as if it had been asked alone, in order
    return (async () => {
      const list = (ev.args && ev.args.changes) || [], seen = [], pid = project.project.id;
      for (const c of list) {
        if (!project.project || project.project.id !== pid) { seen.push("not done: another project was opened"); continue; }
        try { seen.push(String(await applyAction(project, { tool: c.tool, args: c.args }, ps, api, app, known))); } catch (err) { seen.push(`not done: ${(err && err.message) || "it failed"}`); }
      }
      const bad = seen.filter((r) => actionFailed(r));
      return bad.length ? `changed ${list.length - bad.length} of ${list.length}: ${bad[0]}` : `${list.length} changes made`;
    })();
  }
  const a = ev.args || {}, n = (project.project.scenes || []).length, place = (k) => sceneAt(project.project, known, k);
  const isClip = (at) => isVideoClip(project.project.scenes[at]), no = (at) => sceneNo(project.project, project.project.scenes[at].id);
  const grid = gridOf(ps && ps.slots && ps.slots()) || undefined;       // lengths the model makes
  const secs = (pr, sc, s) => snapFrames(s * effFps(sc, pr), "round", grid);
  if (ev.tool === "edit_scene") {
    const at = place(a.scene);
    if (!(at >= 0 && at < n)) return "no such scene";
    if (isClip(at)) return `not changed: scene ${no(at)} is a video clip. It has no prompt, and its length is set by its edges on the timeline`;
    project.edit((pr) => {
      const sc = pr.scenes[at];
      const own = ownerOf(pr, sc);        // a cut's prompt and prefix are the whole uncut scene's
      if (typeof a.text === "string" && a.text.trim()) own.text = a.text.trim();
      if (typeof a.prefix === "string") own.anchor = a.prefix.trim();
      else if (a.project_prefix === true) delete own.anchor;
      if (typeof a.seconds === "number" && a.seconds > 0) { sc.frames = secs(pr, sc, a.seconds); sc.frames_mode = "custom"; }
      return true;
    });
    return `Scene ${no(at)} changed`;
  }
  if (ev.tool === "add_scene") {
    project.edit((pr) => {
      const sc = addScene(pr);
      sc.text = String(a.text || "").trim();
      const first = pr.scenes[0];
      if (first && first !== sc) {                       // a new scene starts with the first scene's references and aspect source, as the person would give it
        if ((first.references || []).length) sc.references = [...new Set([...first.references, ...(sc.references || [])])];
        if (first.source_image && !sc.source_image) sc.source_image = first.source_image;
      }
      const before = Number.isInteger(a.after) ? pr.scenes[sceneAt(pr, known, a.after)] : null;
      pr.scenes.splice(pr.scenes.indexOf(sc), 1);
      pr.scenes.splice(before && before !== sc ? pr.scenes.indexOf(before) + 1 : pr.scenes.length, 0, sc);
      if (before && pr.timeline_manually_ordered && Array.isArray(pr.timeline_order)) {          // a cut ordered by hand plays it there too
        const order = pr.timeline_order.filter((id) => id !== sc.id), at = order.indexOf(before.id);
        order.splice(at < 0 ? order.length : at + 1, 0, sc.id);
        pr.timeline_order = order;
      }
      return true;
    });
    return "Scene added";
  }
  if (ev.tool === "copy_reference") {
    const to = place(a.scene), from = place(a.from_scene);
    if (!(to >= 0 && to < n && from >= 0 && from < n && to !== from)) return "no such scene";
    if (isClip(to)) return `not changed: scene ${no(to)} is a video clip, it uses no references`;
    project.edit((pr) => { const src = ownerOf(pr, pr.scenes[from]), dst = ownerOf(pr, pr.scenes[to]); dst.references = [...(src.references || [])]; if (src.source_image) dst.source_image = src.source_image; else delete dst.source_image; return true; });
    if (app && app.selection) app.selection.pick(project.project.scenes[to].id);        // the media bin shows the references of the picked scene
    return `Scene ${no(to)} uses the references of scene ${no(from)}`;
  }
  if (ev.tool === "run_action" && app) {
    const act = (app.actions || []).find((x) => x.id === a.action);
    if (!act || (act.when && !act.when())) return "that action is not available now";
    const ids = (a.scenes || []).map((k) => (project.project.scenes[place(k)] || {}).id).filter(Boolean);
    if (app.selection && ids.length) ids.forEach((id, i) => app.selection.pick(id, { additive: i > 0 }));
    Promise.resolve().then(() => act.run()).catch((e) => c.toast.warn({ text: `${act.label}: ${(e && e.message) || e}` }));
    return `Started: ${act.label}`;
  }
  if (ev.tool === "set_story" && api) {
    const shown = shownStory(project.project), pid = project.project.id;
    return storyPlan(api, String(a.text || "")).then((plan) => {
      if (!project.project || project.project.id !== pid) return "not done: another project was opened";
      let did = false;
      project.edit((pr) => { did = Boolean(putStory(pr, plan, shown)); return did; });
      return did ? plan.scenes ? `Global prompt rewritten (${plan.scenes.length} scene${plan.scenes.length === 1 ? "" : "s"})` : "Global prompt written into the first scene" : "the global prompt was not changed";
    }, (e) => `Global prompt not changed: ${(e && e.message) || e}`);
  }
  if (ev.tool === "share_reference") {
    const from = place(a.from_scene);
    if (!(from >= 0 && from < n)) return "no such scene";
    let given = 0;
    project.edit((pr) => {
      const src = ownerOf(pr, pr.scenes[from]), fx = pr.fixed_references || {};
      for (const sc of pr.scenes) {
        if (sc === src || ownerOf(pr, sc) !== sc || isVideoClip(sc)) continue;
        const plan = sceneReferences(sc, fx), add = (src.references || []).filter((id) => !plan.ids.includes(id));
        if (add.length && plan.ids.length + add.length <= MAX_REFERENCES) { sc.references = [...(sc.references || []), ...add]; given += 1; }
      }
      return given > 0;
    });
    return given ? `${given} scene${given === 1 ? "" : "s"} got the references of scene ${no(from)}` : "every scene already has them";
  }
  if (ev.tool === "cut_scene") {
    const at = place(a.scene);
    if (!(at >= 0 && at < n)) return "no such scene";
    let did = false;
    project.edit((pr) => { const sc = pr.scenes[at]; did = Boolean(split(pr, sc.id, typeof a.at_seconds === "number" ? Math.round(a.at_seconds * effFps(sc, pr)) : undefined)); return did; });
    return did ? `Scene ${no(at)} cut in two` : "that scene cannot be cut there";
  }
  if (ev.tool === "set_cut_words" && api) {
    return Promise.resolve(api.saveStoryMarkers(a.words)).then(() => `Cut words: ${a.words.join(", ")}`, (e) => `Cut words not saved: ${(e && e.message) || e}`);
  }
  if (ev.tool === "set_project_text") {
    ({ anchor: () => project.setAnchor(a.text), postfix_enabled: () => project.setPostfixEnabled(a.text === true), postfix: () => project.setPostfix(a.text), negative: () => project.setNegative(a.text) })[a.field]?.();
    return `Changed the ${a.field === "anchor" ? "prefix" : String(a.field).replace(/_/g, " ")}`;
  }
  if (ev.tool === "set_variable" || ev.tool === "remove_variable") {
    const list = [...(project.project.variables || [])].map((v) => ({ ...v })), at = list.findIndex((v) => v.name === a.name);
    if (ev.tool === "remove_variable") { if (at >= 0) list.splice(at, 1); } else if (at >= 0) list[at].value = a.value; else list.push({ name: a.name, value: a.value });
    project.setField("variables", list);
    return ev.tool === "remove_variable" ? `Removed $${a.name}` : `Set $${a.name}`;
  }
  if ((ev.tool === "save_shortcut" || ev.tool === "remove_shortcut") && api) {
    const save = async () => {          // a shortcut that exists keeps its place in the library, and stays off when it was off
      const cur = (a.existing && ((await Promise.resolve(api.shortcuts ? api.shortcuts() : null) || {}).shortcuts || []).find((x) => x.name === a.name)) || {};
      return api.saveShortcut({ name: a.name, triggers: a.triggers, replacements: a.replacements, enabled: cur.enabled !== false, category: a.category || cur.category || "", sub_category: a.category && a.category !== cur.category ? "" : cur.sub_category || "" }, a.existing ? a.name : undefined);
    };
    return Promise.resolve(ev.tool === "remove_shortcut" ? api.deleteShortcut(a.name) : save()).then(() => (ev.tool === "remove_shortcut" ? `Deleted shortcut ${a.name}` : `Saved shortcut ${a.name}`), (e) => `Shortcut not saved: ${(e && e.message) || e}`);
  }
  if (ev.tool === "edit_shortcuts" && api) {
    return (async () => {
      let did = 0;
      const known = Object.fromEntries(((await Promise.resolve(api.shortcuts ? api.shortcuts() : null).catch(() => null) || {}).shortcuts || []).map((x) => [x.name, x]));
      try {
        for (const c of a.changes || []) {
          if (c.delete) { await api.deleteShortcut(c.name); did += 1; continue; }
          const cur = known[c.name] || {};
          await api.saveShortcut({ name: c.new_name || c.name, triggers: c.triggers || cur.triggers || [], replacements: c.replacements || cur.replacements || [], enabled: cur.enabled !== false,
            category: "category" in c ? c.category : cur.category || "", sub_category: cur.sub_category || "" }, c.name);
          did += 1;
        }
      } catch (e) { return `Changed ${did} of ${(a.changes || []).length} shortcuts, then: ${(e && e.message) || e}`; }
      return `Changed ${did} shortcut${did === 1 ? "" : "s"}`;
    })();
  }
  if (ev.tool === "set_node_inputs" && ps) {
    const inputs = {};
    for (const x of a.changes || []) (inputs[x.slot] ||= {})[x.input] = x.value;
    return Promise.resolve(ps.save({ inputs })).then(() => saveFailed(ps) || `Changed ${(a.changes || []).length} pipeline input(s)`);
  }
  if (ev.tool === "set_setting" && ps) {
    const spec = (ps.modulesById()[a.module] || { settings: {} }).settings[a.setting];
    if (!spec) return "no such setting";
    const value = a.value;
    return Promise.resolve(ps.setModuleValue(a.module, a.setting, value)).then(() => saveFailed(ps) || `${a.title || a.module}: ${a.label || a.setting} set to ${a.shown ?? value}`);
  }
  if (ev.tool === "set_clip_length" && typeof a.seconds === "number" && a.seconds > 0) {
    project.edit((pr) => { pr.num_frames_per_scene = snapFrames(a.seconds * (Number(pr.frame_rate) || 25), "round", grid); return true; });
    return "Default clip length changed";
  }
  return "unknown change";
}

/** Ask whether the helper may make a change. `ev`: { summary, reason, about: more lines }. -> Promise<boolean>; closing the window means no. */
export function askAction(ev, signal) {
  return new Promise((resolve) => {
    let settled = false;
    const late = setTimeout(() => done(null), Math.max(1, Number.isFinite(ev.left) ? ev.left - 10 : 590) * 1000);          // the server stops waiting after ten minutes and tells the model nothing changed: a later Allow must not change it
    const done = (yes) => { if (settled) return; settled = true; clearTimeout(late); win.close("answered"); resolve(yes); };
    const no = c.button.md({ label: "Disallow", tone: "ghost", onClick: () => done(false) }), yes = c.button.md({ label: "Allow", tone: "primary", onClick: () => done(true) });
    const win = c.modal.generic({ title: "Allow the helper to change the project?", subtitle: ev.reason || "", size: "md", closeOnOutside: false, closeOnEsc: false,
      body: c.region.stack({ gap: "sm", children: [c.text.sm({ text: ev.summary }), ...(ev.about || []).map((text) => c.hint.default({ text }))] }), actions: [no, yes], onClose: () => { if (!settled) { settled = true; resolve(false); } } });
    if (signal) { if (signal.aborted) done(false); else signal.addEventListener("abort", () => done(false)); }          // the request was stopped: the question goes away as a no
  });
}

const PICK = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty", "context_tokens", "thinking", "thinking_helper", "greedy", "seed", "precision", "prefix_cache", "lookup_tokens", "compile_decode", "compact", "thinking_budget", "notes_prompt", "helper_prompt", "helper_text_prompt", "helper_compact_prompt"];

/** The Helper window: a message box in the middle of the screen. The model's own settings are the Enhance tab's. -> the window. */
export function openHelper(app, origin) {
  const p = app.project;
  if (!p.project) { c.toast.warn({ text: "Open a project first." }); return null; }
  let busy = false, win = null, active = 0;
  const slot = () => ((app.pipeline && app.pipeline.slots()) || []).find((x) => x.node === NODE), inputs = () => (slot() || {}).inputs || {};
  const history = c.region.stack({ gap: "sm" });
  const box = c.textarea.md({ label: "Helper", rows: 3, value: draft, placeholder: "e.g. make scene 2 longer, or add a scene where the dog runs away", onInput: (v) => { draft = v; } });
  const send = c.button.md({ label: "Ask helper", minChars: 14, tone: "primary", onClick: () => ask() });
  const stopper = c.button.md({ label: "Stop", tone: "ghost", disabled: true, title: "Stop what the helper is doing", onClick: () => stopAll() });
  const turns = () => { if (!log.has(p.project.id)) log.set(p.project.id, saved(p.project.id)); return log.get(p.project.id); };
  const clear = c.button.md({ label: "Clear", tone: "ghost", title: "Forget this conversation with the helper", onClick: async () => {
    if (turns().length && !(await c.modal.dialogue({ title: "Clear the conversation?", message: "Everything written here is forgotten. Changes the Helper made stay in the project, but their Undo buttons go away with the conversation.", tone: "danger", confirmLabel: "Clear" }).result)) return;
    if (!p.project) return;
    stopAll(); log.set(p.project.id, []); remember(p.project.id, []); Promise.resolve(app.api.enhancerChatClear ? app.api.enhancerChatClear(`helper:${p.project.id}`) : null).catch((err) => c.toast.warn({ text: `The backend did not forget the conversation: ${err.message} Press Clear again when it answers.` })); paint(true); } });
  const later = (f) => (typeof requestAnimationFrame === "function" ? requestAnimationFrame(f) : setTimeout(f, 0));
  let tick = 0;
  // The checklist of a request sits under its message: open while the request works, folded once it is finished, and it keeps the state it ended in.
  const planKey = (x) => (x.plan || []).map((i) => i.state[0]).join("");
  const planOf = (x) => {
    const items = x.plan || [];
    if (!items.length) return [];
    const left = items.filter((i) => i.state === "open").length;
    return [c.collapsible.default({ label: `Checklist: ${items.length - left} of ${items.length} done`, open: x.planOpen !== undefined ? x.planOpen : !x.t1, onToggle: (v) => { x.planOpen = v; },
      body: c.region.stack({ gap: "xs", children: [...items.slice(0, 20).map((i, n) => c.text.sm({ text: `${MARK[i.state] || "○"} ${n + 1}. ${i.text}${i.state === "skipped" && i.note ? ` (${i.note})` : ""}` })),
        ...(items.length > 20 ? [c.hint.default({ text: `and ${items.length - 20} more` })] : [])] }) })];
  };
  // The model's thinking stays folded: a line with a changing phrase and the time since the request began, opened by a click.
  const thoughtOf = (x, working) => {
    if (!x.thinking && !x.live && !(working && !x.reply && !x.t1)) return [];
    const live = !x.t1, secs = Math.max(0, Math.round(((x.t1 || Date.now()) - x.t0) / 1000));
    const doing = x.waiting ? "Waiting for your answer" : x.doing ? DOING[x.doing] || "Working" : "";
    const label = live ? `${doing || PHRASES[(x.seed + Math.floor(secs / 7)) % PHRASES.length]}… ${secs}s` : `Thought for ${secs}s`;
    return [c.collapsible.default({ label, open: x.open, onToggle: (v) => { x.open = v; }, body: c.text.sm({ text: [x.thinking, x.live && `Written so far (not the answer):\n${x.live}`].filter(Boolean).join("\n\n") || "Nothing written yet." }) })];
  };
  // What the helper did, line by line. A change it made has an Undo of its own: settings, the pipeline and shortcuts are not in the editor's Undo.
  const undoKey = (x) => (x.undos || []).map((u) => (u ? `${u.said || "u"}${u.left ? "+" : ""}${u.busy ? "…" : ""}` : "")).join();
  const doneLine = (x, { text, from }) => {
    const mine = from.map((i) => (x.undos || [])[i]).filter(Boolean), open = mine.filter((u) => !u.said || u.left), said = [...new Set(mine.map((u) => u.said).filter(Boolean))];
    const line = c.hint.default({ text: said.length && open.every((u) => u.said) ? `${text} (${said.join("; ")})` : text });
    if (!open.length) return line;
    return c.toolbar.default({ items: [line], trailing: [c.button.sm({ label: "Undo", tone: "ghost", disabled: open.some((u) => u.busy), title: open.every((u) => u.left) ? "Take back what is left of this change: undo the later change of the same place first" : "Take back this change of the helper", onClick: async () => {
      open.forEach((u) => { u.busy = true; });
      paint(true);
      for (const u of [...open].reverse()) {
        try { Object.assign(u, await u.run()); } catch (err) { c.toast.warn({ text: `Not undone: ${(err && err.message) || err}` }); break; }
      }
      open.forEach((u) => { u.busy = false; });
      paint(true);
    } })] });
  };
  /** Make a change for `turn`; its Undo waits for the line that tells of it (`tell`). */
  const make = async (turn, tools, change) => {
    const { result, undo } = await watched(tools, { project: p, ps: app.pipeline, api: app.api }, change);
    return { result, tell: (line) => { if (undo) (turn.undos ||= [])[turn.done.length] = { run: undo }; turn.done.push(line); } };
  };
  let follow = true, pin = true;          // the view follows the answer down, unless the person scrolled up to read
  // A redraw between the press and the release of a click replaces the thing pressed and the click is lost (the thinking line would not open or close
  // while the answer streamed in): redraws wait until the pointer is up.
  let held = false, dirty = false, heldTimer = 0;
  const release = () => { clearTimeout(heldTimer); setTimeout(() => { held = false; if (dirty) { dirty = false; paint(); } }, 0); };
  for (const node of [history.node]) {
    node.addEventListener("pointerdown", () => { held = true; clearTimeout(heldTimer); heldTimer = setTimeout(release, 1500); });
    node.addEventListener("pointerup", release);
    node.addEventListener("pointercancel", release);
  }
  // The stream makes news for every few tokens and a redraw rebuilds the whole history: left unchecked the page spent its time drawing and the input box
  // stopped answering. A redraw happens at most about eight times a second (`now` forces it: a new request, the end of a turn).
  let lastPaint = 0, paintTimer = 0;
  const paint = (now) => {
    const wait = PAINT_MS - (Date.now() - lastPaint);
    if (now === true || wait <= 0) { clearTimeout(paintTimer); paintTimer = 0; lastPaint = Date.now(); return paintNow(); }
    if (!paintTimer) paintTimer = setTimeout(() => { paintTimer = 0; lastPaint = Date.now(); paintNow(); }, wait);
  };
  const paintNow = () => {
    if (helperState.working !== active) helperState.set({ working: active });
    if (held) { dirty = true; return; }
    const sc = scrollParent(history.node);
    follow = pin || !sc || sc.scrollHeight - sc.scrollTop - sc.clientHeight < 160;
    pin = false;
    const t = turns();
    // a finished turn is drawn once and its elements are kept: only the turn that is still working is built again
    const draw = (x) => [c.bubble.you({ text: x.you, who: "You" }), ...planOf(x), ...thoughtOf(x, busy), ...tallied(x.done).map((d) => doneLine(x, d)), x.reply ? c.bubble.model({ text: x.reply, who: "Helper" }) : c.hint.default({ text: x.status || "The helper is working…" })];
    const kept = (x) => { if (!x.t1) return draw(x); const key = `${x.reply.length}|${x.status}|${x.done.length}|${x.thinking.length}|${planKey(x)}|${undoKey(x)}`; if (!x.kept || x.kept.key !== key) x.kept = { key, els: draw(x) }; return x.kept.els; };
    history.set(t.length ? t.flatMap(kept)
      : [c.hint.default({ text: "Ask the helper to change the project. Every change is shown first and needs Allow. It uses the engine model set in Composer > Enhance." })]);
    send.setLabel(busy ? "Interrupt" : "Ask helper");
    send.node.title = busy ? "Stops what the helper is doing and sends your new message. It reads both together." : "";
         // a new message while it works stops that work and is read together with it
    if (stopper.setDisabled) stopper.setDisabled(!busy);
    if (follow) later(() => { const sc = scrollParent(history.node); if (sc) sc.scrollTop = sc.scrollHeight; });
  };
  const stopTurn = (t) => { t.stopped = true; t.abort.abort(); };
  function stopAll() {
    turns().filter((t) => !t.t1).forEach(stopTurn);
    Promise.resolve(app.api.enhancerChatStop ? app.api.enhancerChatStop(`helper:${p.project.id}`) : null).catch(() => {});
  }
  async function ask() {
    const message = draft.trim(), inp = inputs(), eng = engineOf(inp);
    if (!message) return;
    if (!eng) { c.toast.warn({ text: "The helper needs an engine model: set one in Composer > Enhance." }); return; }
    const turn = { you: message, thinking: "", live: "", reply: "", status: "", done: [], t0: Date.now(), t1: 0, open: false, seed: Math.floor(Math.random() * PHRASES.length), stopped: false, abort: new AbortController(), pid: p.project.id, known: numbered(p.project) };
    turns().forEach((t) => { t.open = false; t.planOpen = false; t.kept = null; });            // a new message never leaves a thought open
    turns().filter((t) => !t.t1).forEach(stopTurn);                        // new input stops what is still working; the server then reads the old message together with this one
    log.set(p.project.id, [...turns(), turn]); draft = ""; box.setValue(""); active += 1; busy = true; pin = true; paint(true);
    if (!tick) tick = setInterval(paint, 1000);                    // the clock beside the thinking line
    const shortcuts = await Promise.resolve(app.api.shortcuts ? app.api.shortcuts() : null).then((r) => ((r && r.shortcuts) || []).map((x) => ({ name: x.name, triggers: x.triggers, replacements: x.replacements, enabled: x.enabled, category: x.category, sub_category: x.sub_category }))).catch(() => []);
    const nodeInputs = await inputsOf(app).catch(() => []);
    const cutWords = await Promise.resolve(app.api.storyMarkers ? app.api.storyMarkers() : null).then((r) => (r && r.markers) || []).catch(() => []);
    const body = { conversation: `helper:${p.project.id}`, message, notes: String(p.pref("enhance_notes", "") || ""), helper: { rules: await Promise.resolve().then(() => rulesOf(app, inp)).catch(() => ({})), chat: `${p.project.id}:${Number(p.pref("enhance_chat_epoch", 0)) || 0}`, negative: offersNegative(app.pipeline), sheet: sheetOf(p.project, offersNegative(app.pipeline)) + (cutWords.length ? `\nCut words of the global prompt: ${cutWords.join(", ")}` : "") + modulesLine(app.pipeline) + actionsLine(app), scenes: (p.project.scenes || []).length, settings: catalogOf(app.pipeline), variables: (p.project.variables || []).map((v) => v.name).filter(Boolean), shortcuts, actions: (app.actions || []).filter((x) => !x.when || x.when()).map((x) => ({ id: x.id, label: x.label })), inputs: nodeInputs }, ...Object.fromEntries(PICK.filter((k) => inp[k] !== undefined).map((k) => [k, inp[k]])), temperature: Number.isFinite(Number(inp.helper_temperature)) && inp.helper_temperature !== undefined && inp.helper_temperature !== "" ? Number(inp.helper_temperature) : 0.3, max_length: Number(inp.helper_max_length) || 0, engine_model: eng };
    let r = null, err = null;
    try { r = await app.api.enhancerChatStream(body, hear(turn)); } catch (e) { err = e; }
    if (err && !turn.stopped && !err.status) return resume(turn);          // the connection dropped, not the helper: follow it again
    settle(turn, r, err);
  }
  // the page lost the stream (a refresh, a dropped connection, the server restarting) but the helper may still be working: follow it again, the writing so far is sent again
  async function resume(turn, tries = 0) {
    turn.status = "Reconnecting…"; turn.thinking = ""; turn.live = ""; paint();
    let r = null, err = null;
    try { r = await app.api.enhancerChatAttach(`helper:${turn.pid}`, (ev) => { if (ev.kind !== "begin") hear(turn)(ev); }); } catch (e) { err = e; }
    if (!err && r === null) err = new Error("the helper stopped when the connection was lost (the server may have restarted)");
    else if (err && !turn.stopped && !err.status && tries < 5) { await new Promise((ok) => setTimeout(ok, 1000 * (tries + 1))); return resume(turn, tries + 1); }
    settle(turn, r, err);
  }
  // what a request tells the page, for the turn that shows it: the writing so far, and each question that waits for Allow
  const hear = (turn) => {
    const elsewhere = () => !p.project || p.project.id !== turn.pid;          // an Allow clicked after another project was opened must not change that other project
    return (ev) => {
      if (ev.kind === "edit_request" || ev.kind === "action_request") { turn.asked = turn.asked || new Set(); if (turn.asked.has(ev.id)) return; turn.asked.add(ev.id); }          // a replayed question that is already open is not asked twice
      if (ev.kind === "plan") turn.plan = ev.items; else if (ev.kind === "discard") { turn.live = dropEnd(turn.live, ev.answer); turn.thinking = dropEnd(turn.thinking, ev.thinking); } else if (ev.kind === "doing") { turn.doing = ev.tool || ""; if (p.pref("helper_comments", false) === true && turn.live.trim()) { turn.done.push(turn.live.trim()); turn.live = ""; } } else if (ev.kind === "answer") turn.live += ev.text; else if (ev.kind === "thinking") turn.thinking += ev.text; else if (ev.kind === "status") turn.status = ev.text;
      else if (ev.kind === "edit_request") (async () => {          // a change to one of the enhancer's own system prompts: the same Allow as in the Chat tab
        turn.waiting = true; paint();
        const answer = turn.stopped ? false : await waited(askEdit(ev, turn.abort.signal)), yes = answer === true && !turn.stopped && !elsewhere(), sl = slot();
        turn.waiting = false;
        let saved = yes, why = "", tell = (line) => turn.done.push(line);
        try {
          if (yes && !(sl && app.pipeline)) { saved = false; why = "the Prompt enhancer is not in the pipeline any more"; }
          else if (yes && sl && app.pipeline) {
            ({ tell } = await make(turn, ["edit_prompt"], () => app.pipeline.save({ inputs: { [sl.id]: { [ev.field]: ev.new } } })));
            const bad = saveFailed(app.pipeline);
            if (bad) { saved = false; why = bad.replace(/^Not changed: /, ""); }
          }
        } catch (err) { saved = false; why = String((err && err.message) || "saving failed"); }       // the answer below must go out either way
        tell(answer === null ? `No answer in time: ${ruleName(ev.field)} not changed` : saved ? `Saved the system prompt: ${ruleName(ev.field)}` : (yes ? `Not saved: ${ruleName(ev.field)}` : turn.stopped ? `Stopped: change to ${ruleName(ev.field)} not made` : answer === true ? `Not saved: ${ruleName(ev.field)} (another project was opened)` : `Refused: change to ${ruleName(ev.field)}`));
        paint();
        const sent = answer !== null ? await app.api.enhancerEditDecision(ev.id, yes, why || ((answer === true || turn.stopped) && !yes ? turn.stopped ? "the request was stopped" : "another project was opened, so nothing was changed" : "")).catch(() => null) : null;
        if (answer !== null && !sent) { turn.done.push(yes ? "The answer could not be sent to the Helper, so it does not know whether the change was made." : "The answer could not be sent to the Helper."); paint(); }
        if (sent && sent.unsure) { turn.done.push("The Helper may already have stopped waiting for that answer."); paint(); }
        if (sent && sent.ok === false && saved) { turn.done.push("The Helper had already stopped waiting for that answer, but the change was saved."); paint(); }          // no answer at all: the server says so to the model itself
      })();
      else if (ev.kind === "action_request") (async () => {
        turn.waiting = true; paint();
        const about = turn.stopped || elsewhere() ? [] : await aboutAction(p, ev, app.api, turn.known).catch(() => []);
        const answer = turn.stopped ? false : await waited(askAction({ ...ev, about }, turn.abort.signal)), yes = answer === true && !turn.stopped && !elsewhere();
        turn.waiting = false;
        let result, tell = (line) => turn.done.push(line);
        const tools = ev.tool === "change_many" ? ((ev.args || {}).changes || []).map((x) => x.tool) : [ev.tool];
        const act = () => (elsewhere() ? `Not done: ${ev.summary} (another project was opened)` : applyAction(p, ev, app.pipeline, app.api, app, turn.known));
        try { if (yes && !tools.includes("run_action")) ({ result, tell } = await make(turn, tools, act)); else result = answer === null ? `No answer in time: ${ev.summary} not done` : yes ? await act() : turn.stopped ? `Stopped: ${ev.summary} not done` : answer === true ? `Not done: ${ev.summary} (another project was opened)` : `Refused: ${ev.summary}`; }
        catch (err) { result = `Not done: ${ev.summary} (${err && err.message ? err.message : "it failed"})`; }       // the answer below must go out, or the request waits ten minutes
        tell(result);
        paint();
        const failed = yes && actionFailed(result);
        let told;
        if (yes && !failed && NUMBERING.has(ev.tool)) { turn.known = numbered(p.project); told = { text: numbering(p.project), scenes: turn.known.length }; }
        const sent = answer !== null ? await app.api.enhancerEditDecision(ev.id, yes, failed || (!yes && (answer === true || turn.stopped)) ? String(result) : "", told).catch(() => null) : null;
        if (answer !== null && !sent) { turn.done.push(yes ? "The answer could not be sent to the Helper, so it does not know whether the change was made." : "The answer could not be sent to the Helper."); paint(); }
        if (sent && sent.ok === false && yes && !failed) { turn.done.push("The Helper had already stopped waiting for that answer, but the change was made."); paint(); }        // the model is told what really happened (no answer at all: the server says so itself)
      })();
      paint();
    };
  };
  // the end of a turn: the answer, a stop, or what went wrong
  const settle = (turn, r, err) => {
    if (!err && r && r.stopped) { turn.reply = ""; turn.status = "Stopped."; }
    else if (!err && r && !r.ok) err = new Error(r.status || "the helper could not answer");
    else if (!err && r && r.reply) turn.reply = r.reply;
    if (err) { if (turn.stopped) { turn.reply = ""; turn.status = "Stopped."; } else turn.reply = `No reply: ${(err && err.message) || err}`; }
    turn.open = false; turn.t1 = Date.now(); remember(turn.pid, log.get(turn.pid) || []); active -= 1; busy = active > 0; if (!busy) { clearInterval(tick); tick = 0; } paint(true);
    [...(watchers.get(turn.pid) || [])].forEach((f) => f(turn));          // its own project's: another one may be open by now
  };
  // after a refresh the helper may still be working on the server: follow it, so its writing and its questions show again
  async function attach() {
    if (!app.api.enhancerChatAttach || turns().some((t) => !t.t1)) return;
    let turn = null, heard = null;
    let r = null, err = null;
    try {
      r = await app.api.enhancerChatAttach(`helper:${p.project.id}`, (ev) => {
        if (ev.kind === "begin") {
          turn = { you: String(ev.message || ""), thinking: "", live: "", reply: "", status: "", done: [], t0: Date.now() - (Number(ev.seconds) || 0) * 1000, pid: p.project.id, known: numbered(p.project), t1: 0, open: false, seed: Math.floor(Math.random() * PHRASES.length), stopped: false, abort: new AbortController() };
          log.set(p.project.id, [...turns(), turn]); active += 1; busy = true; pin = true;
          if (!tick) tick = setInterval(paint, 1000);
          heard = hear(turn);
          paint(true);
        } else if (turn) heard(ev);
      });
    } catch (e) { err = e; }
    if (turn) settle(turn, r, err);
  }
  // a turn that still works for a window that was closed: this window shows it as working (clock, Stop) and shows its end
  const adopted = new Set(turns().filter((t) => !t.t1));
  if (adopted.size) {
    active += adopted.size; busy = true; tick = setInterval(paint, 1000);
    const ws = watchers.get(p.project.id) || new Set(); watchers.set(p.project.id, ws);
    ws.add((t) => { if (!adopted.delete(t)) return; active -= 1; busy = active > 0; if (!busy) { clearInterval(tick); tick = 0; } paint(true); });
  }
  win = c.modal.generic({ title: "Helper", subtitle: "acts on the project, you allow each change", size: "lg", origin: origin ? () => origin.node : undefined, body: c.region.stack({ gap: "sm", children: [history, box] }), actions: [clear, stopper, send] });
  const again = () => { if (win.node && !win.node.isConnected) repaint.delete(again); else paint(true); };
  repaint.add(again);
  paint();
  attach();
  return win;
}
