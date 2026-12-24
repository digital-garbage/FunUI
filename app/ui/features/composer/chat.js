// Chat: talk to the enhancer and comment on its last rewrite while "Send everything into chat" is on. Reset starts over.
// The comments are the project's own (editor_settings.enhance_chat); a generate hook hands them to the enhancer node.
import { dropEnd, engineOf, rulesOf as rulesIn, scrollParent } from "../../shell/chatkit.js";
import { composer as c } from "../../composer/composer.js";
import { effFps, effFrames, genUnitId, isGenerative, unitRoot } from "../../shell/scenes.js";
import { sizeOf } from "../../shell/frame_grid.js";
import { RATING_PREFIX } from "../rating/choices.js";
import { sizes } from "../../shell/bin.js";
import { askEdit } from "../../shell/editrequest.js";


const NODE = "FunUIEnhancePrompt";
const COMPACT_AT = 0.8;        // the share of the context window at which the conversation is summarised (the node uses the same)

/** How long a clip of `frames` frames plays, for the VIDEO_LENGTH macro: "5.04 seconds (121 frames at 24 fps)". "" when either is unknown. */
export function lengthText(frames, fps) {
  if (!(frames > 0) || !(fps > 0)) return "";
  const seconds = frames / fps;
  return `${seconds.toFixed(seconds < 10 ? 2 : 1)} seconds (${frames} frames at ${Number(fps.toFixed(2))} fps)`;
}

const COMMON = [[1, 1], [4, 3], [3, 2], [16, 9], [21, 9], [5, 4], [2, 1], [3, 4], [2, 3], [9, 16], [9, 21], [4, 5], [1, 2]];
/** A picture size as an aspect ratio for the ASPECT_RATIO macro: "16:9 landscape (1920 x 1080)". "" when the size is unknown. */
export function aspectText(width, height) {
  if (!(width > 0) || !(height > 0)) return "";
  const r = width / height, near = COMMON.find(([a, b]) => Math.abs(a / b / r - 1) < 0.02);
  const shape = Math.abs(r - 1) < 0.02 ? "square" : r > 1 ? "landscape" : "portrait";
  const name = near ? `${near[0]}:${near[1]}` : r > 1 ? `${r.toFixed(2)}:1` : `1:${(1 / r).toFixed(2)}`;
  return `${name} ${shape} (${width} x ${height})`;
}

/** The target aspect ratio of a scene: its aspect ratio source picture, else the project's size. */
export function aspectOf(project, scene, slots) {
  const known = scene && scene.source_image && sizes.get(scene.source_image);
  return known ? aspectText(known[0], known[1]) : aspectText(...sizeOf(project, slots, [0, 0]));
}

/** The length of the clip a scene is made in: its clips together, each cut sharing one frame. */
export function unitLength(project, scene) {
  if (!project || !scene) return "";
  const group = project.scenes.filter((s) => genUnitId(s) === genUnitId(scene));
  const root = unitRoot(project, genUnitId(scene)) || scene;
  return lengthText(group.reduce((t, s) => t + effFrames(s, project), 0) - Math.max(0, group.length - 1), effFps(root, project));
}

/** Generate hook: the comments of the conversation, the notes and the clip's length and shape go to the enhancer slot. */
export function chatHook({ project, scene, slots, frames }) {
  const settings = project.editor_settings || {}, chat = settings.enhance_chat, slot = (slots || []).find((s) => s.node === NODE);
  const notes = typeof settings.enhance_notes === "string" ? settings.enhance_notes.trim() : "";
  const length = lengthText(frames, effFps(scene, project)), aspect = aspectOf(project, scene, slots);
  if (!slot || (!Array.isArray(chat) && !notes && !length && !aspect)) return null;
  // Comments are part of the conversation, whatever prompt they were made on; with it off the model gets nothing that was said before.
  const mine = (slot.inputs || {}).to_chat === true && Array.isArray(chat) ? chat.filter(Boolean) : [];
  return { inputs: mine.length || notes || length || aspect ? { [slot.id]: { ...(mine.length ? { chat: JSON.stringify(mine) } : {}), ...(notes ? { notes } : {}), ...(length ? { video_length: length } : {}), ...(aspect ? { aspect_ratio: aspect } : {}) } } : {}, notes: [] };
}

/** The notes after the model's REMEMBER / FORGET lines: numbers (or exact texts) are dropped from the list as it was, then new ones are added once. */
export function applyNotes(text, add = [], drop = []) {
  const lines = String(text || "").split("\n").map((x) => x.trim()).filter(Boolean);
  const gone = new Set(drop.map((d) => { const n = Number(String(d).replace(/^#|\.$/g, "")); return Number.isInteger(n) && n >= 1 ? n - 1 : lines.findIndex((x) => x.toLowerCase() === String(d).toLowerCase()); }));
  const kept = lines.filter((_, i) => !gone.has(i));
  for (const a of add.map((x) => String(x).trim()).filter(Boolean)) if (!kept.some((x) => x.toLowerCase() === a.toLowerCase())) kept.push(a);
  return kept.join("\n");
}


/** Every rule the model may edit, as the text in force now (see shell/chatkit.js); the built-in rating line opening is the Rating feature's. */
export const rulesOf = (app, inp) => rulesIn(app, inp, RATING_PREFIX);

/** The prompt a comment is about: the picked scene's own text, as typed. */
function typedOf(app) {
  const open = app.project.project, sc = open && (open.scenes.find((s) => s.id === app.selection.focus) || open.scenes.find(isGenerative));
  const root = sc && isGenerative(sc) ? unitRoot(open, genUnitId(sc)) : null;
  return root ? (root.text || "").trim() : undefined;
}
const drafts = new Map();          // project id -> what is typed and not sent yet: it outlives a change of tab, a closed Composer and another project
const talks = new Map();           // project id -> the message being answered now ({message, live}): it outlives them too
const tabs = new Set();            // the Chat tabs on screen: whichever is open shows how an answer goes on and ends
const firstOf = (r) => Object.values(r.rewrites || {})[0];

// Every message has a chat id that only rises: the enhancer numbers its runs by its clock, and a comment takes the next number after everything it has seen,
// counted on that same clock (the app learns the difference from each reply), so the order holds whichever machine the enhancer runs on.
let skew = 0;
export function learnClock(reply) { if (reply && Number.isFinite(reply.now)) skew = reply.now - Date.now(); }
const idsOf = (...xs) => xs.flat().map((x) => (x && Number.isFinite(x.chat_id) ? x.chat_id : 0));

/** Save one comment on the last rewrite (`last`: the enhancer's latest run, or null). Shared by the Chat tab and the Comment button. */
export function addComment(app, text, last, tail = last) {
  const p = app.project, comment = String(text || "").trim(), now = Array.isArray(p.pref("enhance_chat", [])) ? p.pref("enhance_chat", []) : [];
  if (!comment) return false;
  const ok = last && last.ok, prev = now.length ? firstOf(now[now.length - 1]) : null, here = typedOf(app);
  const fresh = ok && (last.answered ?? last.after) !== prev && app.lastRun.typed !== undefined && app.lastRun.typed === here;      // a rewrite of THIS prompt that nobody has commented on yet
  const chat_id = Math.max(Date.now() + skew, 1 + Math.max(0, ...idsOf(now, last, tail)));
  p.setPref("enhance_chat", [...now, { chat_id, id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, rewrites: fresh ? { whole: last.answered ?? last.after } : {}, comment, ...(tail && tail.prompt_id ? { run: tail.prompt_id } : {}), ...(here === undefined ? {} : { original: here }) }]);
  return true;
}

export { engineOf, scrollParent };

export function chat(app, own) {
  const p = app.project, page = c.region.stack({ gap: "sm" });
  let refocus = false, last = null, all = [], writing = null, tick = 0, stick = true, alive = true, key = "", runs = app.lastRun.n;
  const draft = () => drafts.get((p.project || {}).id) || "", setDraft = (v, id = (p.project || {}).id) => { if (v) drafts.set(id, v); else drafts.delete(id); };
  const talk = () => talks.get((p.project || {}).id) || null, liveNow = () => (talk() || {}).live || null;
  // forced: a person typing the next message must still see this answer arrive
  const tab = { grow: () => { if (liveNow()) draw(true); }, end: () => { refocus = app.dom.typingIn(page.node, "TEXTAREA"); stick = true; look(true); } };
  tabs.add(tab);
  own(() => { alive = false; tabs.delete(tab); clearTimeout(tick); });
  const rounds = () => { const r = p.pref("enhance_chat", []); return Array.isArray(r) ? r : []; };
  const first = firstOf;
  // The conversation opens at its end (newest message and the message box); "Top ^" goes back to the start.
  const scrollTo = (end) => { const sp = scrollParent(page.node); if (sp) sp.scrollTop = end ? sp.scrollHeight : 0; };
  const later = (f) => (typeof requestAnimationFrame === "function" ? requestAnimationFrame(f) : setTimeout(f, 0));
  // While the model writes, the view follows it down, unless the person scrolled up to read.
  function draw(force) {
    const sp = scrollParent(page.node), end = !sp || sp.scrollHeight - sp.scrollTop - sp.clientHeight < 160;
    paint(force);
    if ((liveNow() || writing) && end) later(() => scrollTo(true));
  }
  function paint(force) {
    if (!alive) return;
    const live = liveNow(), replying = Boolean(talk());
    const here = ((app.pipeline && app.pipeline.slots()) || []).some((s) => s.node === NODE);
    const list = rounds(), ok = last && last.ok, next = JSON.stringify([p.project && p.project.id, p.pref("enhance_notes", ""), list, last && (last.answered ?? last.after), here, all.length, p.pref("enhance_chat_epoch", 0)]);
    if (!force && (next === key || app.dom.typingIn(page.node, "TEXTAREA"))) return;       // not under the caret
    key = next;
    if (!p.project) return page.set([c.hint.default({ text: "Open a project first." })]);
    // Comments would reach nothing: said here, the way Enhance says it (they stay, for a pipeline that has one).
    if (!here) return page.set([c.emptyState.default({ icon: "pencil", title: "No prompt enhancer here", hint: "Chat comments go to the enhancer. Add the Prompt enhancer from the Enhance tab." })]);
    const you = (text) => c.bubble.you({ text, who: "You" });
    // A comment can be taken back on its own: every kept one goes along with each prompt.
    const drop = (x) => { const now = rounds(), at = now.findIndex((y) => JSON.stringify(y) === JSON.stringify(x)); if (at < 0) return; p.setPref("enhance_chat", now.filter((_, i) => i !== at)); draw(true); };
    const said = (x) => c.bubble.you({ text: x.comment, who: "You", onRemove: () => drop(x), removeTitle: "Remove this comment: it no longer goes with your prompts" });
    const model = (text) => c.bubble.model({ text, who: "Model" });
    const ck = `${p.project.id}:${Number(p.pref("enhance_chat_epoch", 0)) || 0}`, convo = all.filter((r) => r.conversation === ck && r.ok);
    // "Average output speed: N tokens/s", under what the model wrote (the run's status line carries it).
    const pace = (x) => { const m = /([\d.]+) tokens\/s/.exec(String((x && x.status) || x || "")); return m && Number(m[1]) > 0 ? [c.hint.default({ text: `Average output speed: ${m[1]} tokens/sec` })] : []; };
    const thought = (r) => (r.thinking ? [c.bubble.model({ text: r.thinking, who: "Model (thinking)" })] : []);
    const noted = (r) => [...(r.remember || []).map((x) => `Noted: ${x}`), ...(r.forget || []).map((x) => `Dropped note ${x}`)].map((text) => c.hint.default({ text }));
    let bubbles;
    if (convo.length) {                      // "Send everything into chat": the whole conversation in the order of the chat ids
      const asked = new Set(convo.map((r) => r.prompt_id)), stamped = (x) => Number.isFinite(x.chat_id);
      const under = (r) => list.filter((x) => !stamped(x) && x.run === r.prompt_id).map(said);      // comments from before they had an id: under the rewrite they were about
      const rows = [...convo.map((r, i) => ({ at: Number.isFinite(r.chat_id) ? r.chat_id : -1 + i / (convo.length + 1), bubbles: [you(r.asked ?? r.before), ...thought(r), model(r.answered ?? r.after), ...pace(r), ...noted(r), ...(r.compacted ? [c.hint.default({ text: "The earlier conversation was summarised here to fit the context window." }), ...(r.summary ? [c.collapsible.default({ label: "Summary the model now works from", body: c.text.sm({ text: r.summary }) })] : [])] : []), ...under(r)] })),
        ...list.filter(stamped).map((x) => ({ at: x.chat_id, bubbles: [said(x)] }))].sort((a, b) => a.at - b.at);
      bubbles = [...rows.flatMap((x) => x.bubbles), ...list.filter((x) => !stamped(x) && !asked.has(x.run)).map(said)];
    } else {
      bubbles = [...list.flatMap((r) => [first(r) ? model(first(r)) : null, said(r)]),
        ...(ok ? [c.hint.default({ text: `Last rewrite of: ${String(last.asked ?? last.before ?? "").slice(0, 80)}` }), ...thought(last), model(last.answered ?? last.after), ...pace(last)] : []),
        ...(!list.length && !ok ? [c.hint.default({ text: "Generate once with the enhancer on, then comment here." })] : [])];
    }
    // An answer that is still forming: the message, the model's thinking and its words so far.
    if (live) bubbles.push(you(live.message), ...(live.thinking ? [c.bubble.model({ text: live.thinking, who: "Model (thinking)" })] : []), live.answer ? model(live.answer) : c.hint.default({ text: live.status || "The model is writing…" }), ...(live.tps ? [c.hint.default({ text: `Average output speed: ${live.tps} tokens/sec` })] : []));
    // A rewrite that is running inside a generation: what the model has written so far, as it forms.
    if (writing && !live) bubbles.push(c.hint.default({ text: `Writing: ${writing.label}` }), ...(writing.thinking ? [c.bubble.model({ text: writing.thinking, who: "Model (thinking)" })] : []), writing.answer ? model(writing.answer) : c.hint.default({ text: writing.status || "The model is writing…" }));
    bubbles = bubbles.filter(Boolean);
    const lastEntry = convo.length && convo[convo.length - 1], cx = lastEntry && lastEntry.context, cxFor = lastEntry && lastEntry.kind === "chat" ? "last chat reply" : "last rewrite";
    if (cx) bubbles.push(c.hint.default({ text: `Context (${cxFor}): about ${cx.used.toLocaleString("en-US")} of ${cx.window.toLocaleString("en-US")} tokens (${Math.round(100 * cx.used / cx.window)}%). ${cx.compact ? `Summarised at ${Math.round(100 * COMPACT_AT)}%.` : "Summarising is off."}` }));      // as of the last request
    const notesBox = c.collapsible.default({ label: `Notes (${String(p.pref("enhance_notes", "") || "").split("\n").filter((x) => x.trim()).length})`,
      body: c.region.stack({ gap: "xs", children: [c.hint.default({ text: "Standing instructions, one per line. Every rewrite and chat reply starts with them; the model can add and drop lines when you tell it something lasting." }),
        c.textarea.md({ label: "Notes", rows: 4, value: String(p.pref("enhance_notes", "") || ""), placeholder: "e.g. warm light, no rain", onCommit: (v) => { p.setPref("enhance_notes", v.trim()); draw(true); } })] }) });
    const box = c.textarea.md({ label: "Message", rows: 2, value: draft(), placeholder: "Ask something, or leave a comment: warmer light, no rain", onInput: (v) => setDraft(v) });
    // A comment waits and goes with the next prompt; a message gets an answer now (needs a conversation and an encoder of its own).
    const slot = ((app.pipeline && app.pipeline.slots()) || []).find((x) => x.node === NODE), inp = (slot && slot.inputs) || {};
    const tail = convo.length ? convo[convo.length - 1] : last;
    const comment = () => { if (addComment(app, draft(), last, tail)) { setDraft(""); draw(true); } };
    const eng = engineOf(inp), canChat = inp.to_chat === true && Boolean(inp.encoder_file || eng);
    // The model proposes a change to one of its own rules: the person decides, an allowed text is saved into the project.
    const proposal = async (ev, sl, sentIn) => {
      const answer = await askEdit(ev);
      if (answer === null) return;                                  // no answer in time: the server tells the model so itself
      let why = "";
      try {
        if (answer && (p.project && p.project.id) !== sentIn) {          // the rule belongs to the project the message was sent from
          why = "another project was opened"; c.toast.warn({ text: "The change was not made: another project was opened meanwhile." });
        } else if (answer && !(sl && app.pipeline)) why = "the Prompt enhancer is not in the pipeline any more";
        else if (answer && sl && app.pipeline) {
          await app.pipeline.save({ inputs: { [sl.id]: { [ev.field]: ev.new } } });
          const bad = ((app.pipeline.saveNotes && app.pipeline.saveNotes()) || []).find((n) => /^could not save/i.test(String(n)));       // save() reports a failure as a note, it does not throw
          const refusal = ((app.pipeline.writeRefusals && app.pipeline.writeRefusals()) || [])[0];
          if (bad) why = String(bad); else if (refusal) why = String(refusal);
        }
      } catch (err) { why = String((err && err.message) || "saving failed"); }       // the model is told what really happened, never left waiting
      await app.api.enhancerEditDecision(ev.id, answer, why).catch(() => c.toast.warn({ text: "The answer could not be sent to the model, so it does not know whether the change was made." }));
    };
    const shown = () => (p.project.scenes || []).find((s) => s.id === app.selection.focus && isGenerative(s)) || (p.project.scenes || []).find(isGenerative);
    const say = async () => {
      const message = draft().trim(), sentIn = p.project && p.project.id;
      if (!message || talks.has(sentIn)) return;
      const now = { message, live: null };
      talks.set(sentIn, now); setDraft(""); draw(true);
      const pick = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty", "max_length", "compact", "context_tokens", "thinking", "thinking_chat", "greedy", "seed", "encoder_file", "engine_model", "self_edit", "precision", "prefix_cache", "lookup_tokens", "compile_decode", "chat_prompt", "notes_prompt", "compact_prompt", "edit_prompt", "edit_text_prompt"];
      try {
        const body = { conversation: ck, message, comments: list.map((x) => x.comment), notes: String(p.pref("enhance_notes", "") || ""), video_length: unitLength(p.project, shown()), aspect_ratio: aspectOf(p.project, shown(), app.pipeline && app.pipeline.slots()), ...Object.fromEntries(pick.filter((k) => inp[k] !== undefined).map((k) => [k, inp[k]])), ...(eng ? { engine_model: eng } : {}) };
        if (eng && inp.self_edit) body.rules = await rulesOf(app, inp);      // the rules the model may read and propose changes to
        let r;
        if (eng) {          // the engine writes it in front of you, piece by piece
          const live = now.live = { message, thinking: "", answer: "", status: "" };
          let queued = false;
          const show = () => { if (queued) return; queued = true; later(() => { queued = false; tabs.forEach((t) => t.grow()); }); };
          try {
            r = await app.api.enhancerChatStream(body, (ev) => {
              if (ev.kind === "discard") { live.thinking = dropEnd(live.thinking, ev.thinking); live.answer = dropEnd(live.answer, ev.answer); } else if (ev.kind === "thinking") live.thinking += ev.text; else if (ev.kind === "answer") live.answer += ev.text; else if (ev.kind === "status") live.status = ev.text; else if (ev.kind === "end" && ev.tps) live.tps = ev.tps;
              else if (ev.kind === "edit_request") proposal(ev, slot, sentIn);
              show();
            });
          } finally { now.live = null; }
          if (r && !r.ok) throw new Error(r.status || "the model could not answer");
        } else r = await app.api.enhancerChat(body);
        if (r && r.compacted) c.toast.warn({ text: "The conversation was getting long: the earlier turns were summarised." });
        if (r && ((r.remember || []).length || (r.forget || []).length) && (p.project && p.project.id) === sentIn) p.setPref("enhance_notes", applyNotes(p.pref("enhance_notes", ""), r.remember, r.forget));
      } catch (e) { setDraft([message, drafts.get(sentIn) || ""].filter((x) => x.trim()).join("\n\n"), sentIn); c.toast.warn({ text: `No reply: ${(e && e.message) || e}` }); }
      talks.delete(sentIn);
      tabs.forEach((t) => t.end());
    };
    page.set([c.label.section({ text: "Chat" }), c.hint.default({ text: "Send gets an answer now. Comment is kept and goes with the next prompt as part of one message. Both need \"Send everything into chat\" (Enhance tab): with it off the enhancer gets each prompt alone, and what was said here stays out. Reset starts over." }),
      c.region.stack({ gap: "sm", children: bubbles }), notesBox, box,
      c.toolbar.default({ items: [c.button.sm({ label: "Send", tone: "primary", busy: Boolean(replying), disabled: !canChat || replying, title: replying ? "The model is answering" : canChat ? "Send a message and get an answer now" : "Needs \"Send everything into chat\" and an Engine model in the Enhance tab", onClick: say }), c.button.sm({ label: "Comment", disabled: inp.to_chat !== true, title: inp.to_chat === true ? "Kept for the next Generate: it goes with that prompt as part of one message" : "Needs \"Send everything into chat\" in the Enhance tab", onClick: comment })], trailing: [c.button.sm({ label: "Refresh", tone: "ghost", title: "Reload the conversation from the enhancer", onClick: () => { stick = true; look().then(() => draw(true)); } }), c.button.sm({ label: "Top ^", tone: "ghost", title: "Back to the start of the conversation", onClick: () => scrollTo(false) }), c.button.sm({ label: "Reset", tone: "ghost", title: "Forget the conversation and the comments, and start over", disabled: !list.length && !convo.length, onClick: async () => { const pid = p.project && p.project.id; if (!(await c.modal.dialogue({ title: "Reset the chat?", message: "The conversation and every comment kept for the next Generate are forgotten.", tone: "danger", confirmLabel: "Reset" }).result) || !p.project || p.project.id !== pid) return; p.setPref("enhance_chat", []); p.setPref("enhance_chat_epoch", (Number(p.pref("enhance_chat_epoch", 0)) || 0) + 1); draw(true); } })] })]);
    if (refocus) { refocus = false; const t = box.node.tagName === "TEXTAREA" ? box.node : box.node.querySelector("textarea"); if (t) { t.focus(); if (t.setSelectionRange) t.setSelectionRange(t.value.length, t.value.length); } }        // the caret returns to the message being typed
  }
  const look = (force) => app.api.enhancerRuns().then((r) => { learnClock(r); all = r.runs || []; last = all.filter((x) => x.kind !== "chat").slice(-1)[0] || null; draw(force); if (stick) { stick = false; later(() => scrollTo(true)); } }).catch(() => { if (force) draw(true); });
  // The engine's own writing is not in the backend's log or queue, so the tab asks for it while it is open.
  const watch = () => Promise.resolve().then(() => app.api.enhancerLive()).then((r) => {
    const was = writing, now = r && r.id && !r.done ? r : null;
    if (JSON.stringify(now) !== JSON.stringify(was)) { writing = now; if (alive && !app.dom.typingIn(page.node)) { if (was && !now) { stick = true; look(); } else draw(true); } else if (alive && was && !now) { refocus = true; look(true); } }       // a finished rewrite shows even while the next message is being typed
  }).catch(() => {}).finally(() => { if (alive) { tick = setTimeout(watch, writing ? 600 : 2000); if (tick && tick.unref) tick.unref(); } });
  watch();
  own(app.on((what) => { if (what === "open" || app.lastRun.n !== runs) { runs = app.lastRun.n; look(); } else draw(); }));
  if (app.pipeline && app.pipeline.subscribe) own(app.pipeline.subscribe(() => draw()));      // a pipeline that gains or loses the enhancer
  draw(true);
  look();
  return page;
}
