// The project: an ordered list of scenes, and the only thing in the app that
// has to survive a reload.
//
// Held here rather than in the timeline that draws it, for the reason the
// pipeline is held in boot: one store of live values. A timeline that owned the
// project would make "what is on screen" and "what a run uses" two questions
// with two answers.
//
// Saving is DEBOUNCED and last-write-wins per project. Typing a prompt is one
// edit per keystroke and each is a PUT of the whole project; without this the
// server answers them out of order and an older body lands last.
//
// Another window may have saved the project meanwhile. The server refuses a
// save made from an older copy and answers with the newer one; both sets of
// changes are joined (merge.js) and saved again.

const BASE = "/fun/api/projects";

/**
 * A scene id the server will keep.
 *
 * Twelve hex characters is what core/projects.py generates and the only shape it
 * accepts back; anything else it replaces with one of its own. Minting a valid
 * one here means a new scene is addressable the moment it appears, instead of
 * being unselectable until a save round trip has answered.
 */
function newId() {
  const bytes = new Uint8Array(6);
  (globalThis.crypto || {}).getRandomValues?.(bytes);
  return [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function json(method, path, body, keepalive) {
  const text = body === undefined ? undefined : JSON.stringify(body);
  const res = await reach(path, {
    method, keepalive: Boolean(keepalive) && bytes(text || "") < KEEPALIVE,        // browsers refuse a keep-alive request over 64 KiB: a big project is sent the normal way
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: text,
  });
  if (!res.ok) {
    let said = null;
    try { said = await res.json(); } catch { /* not JSON */ }
    throw Object.assign(new Error(((said && said.problems) || [])[0] || (said && said.error) || `HTTP ${res.status}`), { status: res.status, newer: said && said.project });
  }
  return res.status === 204 ? null : res.json();
}

import { reach } from "./api.js";
import { dropMedia, missingMedia, startsWith } from "./edits.js";
import { merge } from "./merge.js";
import { ownerOf, UNIT_FIELDS } from "./scenes.js";

export const list = () => json("GET", BASE).then((d) => d.projects || []);
export const create = (name) => json("POST", BASE, { name });
export const read = (id) => json("GET", `${BASE}/${encodeURIComponent(id)}`);
export const remove = (id) => json("DELETE", `${BASE}/${encodeURIComponent(id)}`);
const put = (project, keepalive) => json("PUT", `${BASE}/${encodeURIComponent(project.id)}`, project, keepalive);

/**
 * createProject({ onChange, onError }) -> the live project.
 *
 * `onChange` fires for anything that alters what is on screen, including the
 * selection. Nothing here draws; the timeline subscribes.
 */
const TYPING = 1200;       // ms after the last keystroke that still counts as typing
const LONGEST = 60000;     // ms an edit may wait for a pause before it is saved anyway
const AGAIN = 15000;       // ms until a save that failed is tried again
const KEEPALIVE = 60000;   // bytes a request may carry to outlive the page
const bytes = (text) => new TextEncoder().encode(text).length;
const KEPT = ["editor_settings", "models", "updated_at"];

/** `fn(doc)` on a project that is not open: read, changed, saved. When another window saves in between, once more on what it wrote. */
async function elsewhere(id, fn) {
  for (let tries = 3; ; tries -= 1) {
    const doc = await read(id);
    if (!fn(doc)) return false;
    try { await put(doc); return true; } catch (err) { if (err.status !== 409 || !tries) throw err; }
  }
}

export function createProject({ onChange, onError, onOpen, onStep, onSaved, onJoined, keepConsistent, beforeSwitch = async () => {} } = {}) {
  let project = null;
  let selected = null;
  // Every project this browser knows about, for the File menu. Read once at
  // startup and kept in step here rather than re-fetched each time the menu
  // opens: a listing is not a thing that changes behind the user's back.
  let recent = [];
  // Undo, the cheap way: a project is plain JSON and a few kilobytes, so a
  // snapshot before each edit costs nothing worth measuring and needs no
  // per-action inverse. Bounded, or a long session keeps every version of a
  // project it has ever had.
  // ponytail: whole-project snapshots, capped at 40. Per-field diffs only if a
  // project ever gets big enough for the copy to show up in a profile.
  const LIMIT = 40;
  let past = [];
  let future = [];
  // The selection travels with the snapshot. It is view state and not saved,
  // but undoing a removal and landing on a different scene than the one that
  // came back is not what anyone means by "take that back".
  const copy = () => ({ project: JSON.parse(JSON.stringify(project)), selected });
  let timer = null;
  let lastKey = 0;
  if (typeof document !== "undefined") document.addEventListener("keydown", () => { lastKey = Date.now(); }, true);
  let saving = null;      // the PUT in flight, so a queued one waits for it
  let dirty = false;
  let since = 0;          // when the oldest edit not yet written was made
  // Bumped by every open/newProject/importProject, BEFORE their own await --
  // so a switch that starts and then loses a race (two imports, or an import
  // overlapping an open()) can tell, once its fetch finally answers, that a
  // NEWER switch already won and abandon its own result instead of clobbering
  // whatever the user is actually looking at now.
  let generation = 0;
  let base = null;            // {id, text}: the open project as the server last had it, what another window's changes are told from
  const synced = (doc) => { base = { id: doc.id, text: JSON.stringify(doc) }; return doc; };
  const filled = {};          // scene id -> the fields the server filled in: not a change anyone made
  let gone = "";              // the id of the open project once it was deleted in another window: nothing of it can be saved
  let fresh = false;          // the open project was made just now (it takes the live pipeline as its own)

  // `keepConsistent(project)` restates what must follow from an edit (audio lanes follow their clips) before anyone is told.
  const changed = () => { if (project && keepConsistent) keepConsistent(project); if (onChange) onChange(); };

  /** Before an edit. Anything that changes what is SAVED calls this; selecting
   *  a scene does not, because a view is not an edit. */
  // `typing` names the text field being typed in: letters typed there without a pause are one undo step together.
  let typed = { key: "", at: 0 };
  const PAUSE = 1000;
  function remember(typing = "") {
    if (!project) return;
    const going = typing && typing === typed.key && past.length && Date.now() - typed.at < PAUSE;
    typed = { key: typing, at: Date.now() };
    if (going) { future = []; return; }
    past.push(copy());
    if (past.length > LIMIT) past.shift();
    // A new edit ends the redo line. Keeping it would let a user redo their way
    // into a version that never followed from what they are looking at.
    future = [];
  }

  function step(from, to) {
    if (!project || !from.length) return false;
    typed = { key: "", at: 0 };
    to.push(copy());
    const was = from.pop();
    // Same reason open/newProject/importProject/start bump it: an undo/redo
    // is also "a different project is open now" (the comment on opened() two
    // lines below already says so), and an in-flight switch that started
    // before this must not still be allowed to land on top of it once its
    // own fetch catches up.
    generation += 1;
    const kept = KEPT.map((k) => project[k]);       // preferences and the chosen pipeline are not edits: stepping back never takes them with it
    project = was.project;
    KEPT.forEach((k, i) => { if (kept[i] !== undefined) project[k] = kept[i]; });
    selected = was.selected;
    // The scene that was selected may be gone -- stepping FORWARD into a state
    // where it had been removed. Fall back rather than leaving a selection that
    // names nothing, which reads as "no scene" in every panel that draws it.
    if (!(project.scenes || []).some((sc) => sc.id === selected)) {
      selected = (project.scenes || [])[0]?.id ?? null;
    }
    const listed = recent.find((p) => p.id === project.id);
    if (listed && project.name) listed.name = project.name;
    scheduleSave();
    changed();                            // still the same project: what follows a project (the playhead, what is picked, its preview) stays
    if (onStep) onStep();
    return true;
  }
  // A DIFFERENT project is open now -- which is not the same event as a field
  // changing, and the things that follow a project are not the things that
  // follow an edit. Fired by every route in: start, open, new.
  const opened = () => { changed(); if (onOpen) onOpen(project); };
  const forget = () => { past = []; future = []; typed = { key: "", at: 0 }; };

  function scheduleSave() {
    // The object THIS edit actually touched, captured now -- not read back
    // later from `project`, which can point somewhere else entirely by the
    // time this timer fires (a project switch started and finished in
    // between). Without this, an edit made in the gap between a switch
    // starting and completing was silently lost: mutated on the right object,
    // then saved -- once the timer finally fired -- against whatever project
    // had since replaced it.
    //
    // One set of flags is enough: a switch writes the edits of its own gap before it replaces the project (settle).
    const target = project;
    if (!dirty) since = Date.now();
    dirty = true;
    if (timer) clearTimeout(timer);
    const every = Number(target && target.editor_settings && target.editor_settings.autosave_sec);
    const left = () => Math.max(0, LONGEST - (Date.now() - since));
    const tick = () => {
      // Never save under someone's fingers: wait until they have stopped typing, but not for ever.
      const wait = Math.min(TYPING - (Date.now() - lastKey), left());
      if (wait > 0) timer = setTimeout(tick, wait);
      else flush(target);
    };
    const pause = (every > 0 ? every : 3) * 1000;
    timer = setTimeout(tick, Math.min(pause, left()));
  }

  let saveFailed = false;
  /** Before another project replaces this one: its edits must have reached the server, or it stays open. */
  async function saved() {
    await flush();
    if (project && gone === project.id) { dirty = false; return; }
    if (saveFailed && dirty) throw new Error("This project could not be saved, so it stays open. Check the connection and try again.");
  }
  /** Edits made while the next project was on its way are written too, before it takes the place of this one. */
  async function settle(mine) {
    while (dirty && mine === generation) await saved();
    return mine === generation;
  }
  async function flush(target = project, leaving = false) {
    if (timer) { clearTimeout(timer); timer = null; }
    if (!target || !dirty) return saving;           // nothing new to write, but one on its way is waited for
    // One PUT at a time. Two overlapping writes of a whole project can land in
    // either order, and the loser is a version of the project the user has
    // already moved past.
    if (saving) { await saving.catch(() => {}); if (!dirty) return saving; }      // another flush wrote it meanwhile: wait for that write
    // Undo and Redo put another object in place of the open project: what is written, and what learns the server's stamp, is the one that is open.
    const latest = () => (project && project.id === target.id ? project : target);
    const write = async (tries) => {
      dirty = false;
      const sent = latest(), body = { ...sent };
      let saved;
      try { saved = await put(body, leaving); } catch (err) {
        if (err.status !== 409 || !err.newer || !tries) throw err;
        join(latest(), err.newer);
        return write(tries - 1);
      }
      saveFailed = false;
      // Only the fields the server owns are taken back: replacing the whole
      // project would overwrite whatever was typed while the PUT was in flight.
      if (saved && target.id === saved.id) { latest().updated_at = sent.updated_at = saved.updated_at; fill(sent, saved); synced(saved); }
      if (onSaved) onSaved(target.id);
    };
    saving = write(3).catch((err) => {
      const first = !saveFailed;
      dirty = true; saveFailed = true;    // it is still unsaved, so say so
      since = Date.now();                 // and the next try waits its turn again
      if (err.status === 404 && gone !== target.id) gone = target.id;
      else if (gone === target.id) return;
      if (onError) onError(err, first);
      if (gone === target.id) return;                     // deleted elsewhere: trying again cannot help
      if (!timer && latest() === project) { timer = setTimeout(() => flush(latest()), AGAIN); if (timer.unref) timer.unref(); }        // tried again without waiting for the next edit
    }).finally(() => { saving = null; });
    return saving;
  }

  /** The server fills in what a scene made here did not say yet: taken over, or it would look like a change of this window's. */
  function fill(target, saved) {
    const add = (to, from, note) => Object.keys(from).forEach((k) => { if (to[k] === undefined && from[k] !== undefined) { to[k] = from[k]; if (note) note[k] = from[k]; } });
    add(target, saved);
    (target.scenes || []).forEach((sc) => { const same = (saved.scenes || []).find((s) => s.id === sc.id); if (same) add(sc, same, (filled[sc.id] ||= {})); });
  }
  /** Another window saved `target` first: its changes and the ones made here, together, in the same object. */
  function join(target, newer) {
    const from = base && base.id === target.id ? JSON.parse(base.text) : newer;
    const both = merge(from, JSON.parse(JSON.stringify(target)), newer);
    Object.keys(target).forEach((k) => delete target[k]);
    Object.assign(target, both, { updated_at: newer.updated_at });
    synced(newer);
    if (target !== project) return;
    if (!sceneAt(selected)) selected = (project.scenes || [])[0]?.id ?? null;
    forget();                             // the steps back belong to a copy without the other window's changes
    changed();
    if (onJoined) onJoined();
  }

  const sceneAt = (id) => (project ? (project.scenes || []).find((s) => s.id === id) : null);

  return {
    get project() { return project; },
    get fresh() { return fresh; },
    get filled() { return filled; },
    get scenes() { return project ? project.scenes || [] : []; },
    get selectedId() { return selected; },
    get selected() { return sceneAt(selected); },

    /** The most recent project, or a new one when there are none. */
    get recent() { return recent; },

    async start(tell = () => {}) {
      // Guarded like open/newProject/importProject, and for the same reason:
      // the page's own handlers (the File menu, the hidden file input) are
      // wired up by build() well before this is awaited, and both of start()'s
      // own network calls are real gaps a user's own click can finish inside
      // of. Losing this race used to mean start() caught up later and
      // silently reverted a switch the user had already made, with no error.
      const mine = ++generation;
      const found = await list();
      if (mine !== generation) return project;
      recent = found;
      let opened_ = null;
      const closed = [];
      for (const one of found) {
        try { opened_ = await read(one.id); break; } catch (err) {
          if (!(err.status >= 400 && err.status < 500)) throw err;          // the server does not answer: the next project would fail too
          closed.push(one.name || "Untitled");
        }
        if (mine !== generation) return project;
      }
      const made = !opened_;
      if (made) opened_ = await create("Untitled");
      if (mine !== generation) return project;
      project = synced(opened_);
      fresh = made;
      if (made) recent = [{ id: project.id, name: project.name }, ...found];
      if (closed.length) tell(`${closed.map((n) => `“${n}”`).join(", ")} could not be opened: the project file cannot be read. It was kept, and the Log names it.`);
      selected = (project.scenes || [])[0]?.id ?? null;
      forget();                           // a project just opened has no past
      opened();
      return project;
    },

    async open(id) {
      const mine = ++generation;
      await beforeSwitch(); await saved();     // an edit still landing elsewhere (the pipeline) reaches THIS project first
      const found = await read(id);
      // A newer switch already won this race (another open/new/import started
      // after this one and has already landed) -- applying this one now would
      // silently pull the user back to a project they already left.
      if (!(await settle(mine))) return project;
      project = synced(found);
      fresh = false;
      selected = (project.scenes || [])[0]?.id ?? null;
      forget();                           // a project just opened has no past
      opened();
      return project;
    },

    async newProject(name) {
      const mine = ++generation;
      await beforeSwitch(); await saved();
      const made = await create(name);
      const go = await settle(mine).catch((err) => { remove(made.id).catch(() => {}); throw err; });
      if (!go) {
        // Superseded by a newer switch -- this one already created a real
        // project on the server that nothing will ever show. Best-effort:
        // a failed cleanup leaves an orphan, which is the pre-existing
        // (worse) behaviour, not a new one.
        remove(made.id).catch(() => {});
        return project;
      }
      project = synced(made);
      fresh = true;
      recent = [{ id: project.id, name: project.name }, ...recent];
      selected = (project.scenes || [])[0]?.id ?? null;
      forget();                           // a project just opened has no past
      opened();
      return project;
    },

    /** Where "Save Project File" downloads FROM, for the current project. */
    downloadUrl() { return project ? `${BASE}/${encodeURIComponent(project.id)}/download` : null; },

    /**
     * A project file from disk, as its own new project -- moving a project
     * between machines, not restoring one in place. The file's own id is
     * never kept (the server strips it too, but a project already open in
     * THIS browser with that id must not be what a stale double-check relies
     * on): imported always means "another one", even from the very checkout
     * it came from.
     */
    async importProject(data, tell = () => {}) {
      const mine = ++generation;
      await beforeSwitch(); await saved();
      const imported = await json("POST", `${BASE}/import`, data);
      const here = await json("GET", "/fun/api/media").then((r) => new Set((r.media || []).map((m) => m.id)), () => null);       // no answer: nothing is known to be missing
      const go = await settle(mine).catch((err) => { remove(imported.id).catch(() => {}); throw err; });
      if (!go) {
        remove(imported.id).catch(() => {});   // superseded -- see newProject()
        return project;
      }
      const unread = imported.unread || [];
      delete imported.unread;
      project = synced(imported);
      fresh = false;
      recent = [{ id: project.id, name: project.name }, ...recent];
      selected = (project.scenes || [])[0]?.id ?? null;
      // a project file carries no media: a picture it named that is not in this bin is let go
      const lost = (id) => Boolean(here) && !here.has(id);
      const carried = dropMedia(project, lost);
      if (carried) tell("Some pictures of this project are not in your media bin, so their slots are empty now. A project file carries no media.");
      const away = missingMedia(project, lost), named = [["videos", "video clip"], ["sounds", "sound"], ["pictures", "picture overlay"]]
        .filter(([key]) => away[key]).map(([key, word]) => `${away[key]} ${word}${away[key] > 1 ? "s" : ""}`);
      if (named.length) tell(`Not in your media bin: ${named.join(", ")}. They stay on the timeline but have nothing to play. Add the files to the bin and put them on the timeline again, or remove them.`);
      if (unread.length) tell(`Some of this file could not be read and was left out: ${unread.slice(0, 5).join(", ")}${unread.length > 5 ? ` and ${unread.length - 5} more` : ""}.`);
      forget();
      opened();
      // the cleared state is what the server keeps too (not through the edit timer: a pending edit of the old project must stay pending)
      if (carried) put({ ...imported }).then((saved) => { if (saved) { imported.updated_at = saved.updated_at; if (project === imported && !dirty) synced(saved); } }).catch((err) => { if (onError) onError(err); });
      return project;
    },

    select(id) {
      if (!sceneAt(id) || id === selected) return;
      selected = id;
      changed();                          // selection is not saved: it is a view
    },

    /** What it is called. The listing in the File menu reads this too, so both
     *  move together rather than the menu going stale until a reload. */
    rename(name) {
      const clean = String(name || "").trim();
      if (!project || !clean || project.name === clean) return;
      remember();
      project.name = clean;
      const listed = recent.find((p) => p.id === project.id);
      if (listed) listed.name = clean;
      scheduleSave();
      changed();
    },

    /** What the whole project generates at, whichever scene is current. */
    get video() { return (project && project.video) || {}; },

    setVideo(key, value) {
      if (!project) return;
      project.video = project.video || {};
      if (project.video[key] === value) return;
      remember();
      project.video[key] = value;
      scheduleSave();
      // The timeline's clip widths and its ruler are computed from the project's
      // length. This said "nothing on screen draws from this" and was true when
      // it was written -- the timeline started reading it an hour later, and a
      // comment is not a thing the next change has to keep true.
      changed();
    },

    /** One undo step for a compound change: `fn(project)` mutates the open project in place
     *  (see edits.js). Returns what fn returned; a falsy answer means nothing changed, and nothing is kept. */
    edit(fn) {
      if (!project) return false;
      const before = JSON.stringify(project);
      const redo = future, undo = past.slice();          // an edit that changes nothing leaves undo and redo alone
      remember();
      let result;
      try { result = fn(project); } catch (err) {         // a half-made edit must not stay in memory to be saved by the next one
        Object.keys(project).forEach((k) => delete project[k]);
        Object.assign(project, JSON.parse(before));
        past = undo; future = redo;
        throw err;
      }
      if (!result || JSON.stringify(project) === before) { past = undo; future = redo; return result; }
      if (!sceneAt(selected)) selected = ((project.scenes || [])[0] || {}).id || null;     // the selected scene was removed
      scheduleSave();
      changed();
      return result;
    },

    /** Any project-level field. `quiet` is for what the app maintains by itself (the pipeline's copy):
     *  saved, but not an edit a person made, so not an undo step. */
    setField(key, value, { quiet = false } = {}) {
      if (!project) return;
      if (!quiet) remember();
      project[key] = value;
      scheduleSave();
      if (!quiet) changed();
    },

    /** The negative prompt, whichever scene is current -- a project-level
     *  choice, the same as video, not a per-scene one. */
    get negative() { return (project && project.negative) || ""; },

    setNegative(value) {
      if (!project) return;
      if (project.negative === value) return;
      remember("negative");
      project.negative = value;
      scheduleSave();
      changed();
    },

    /** Text prepended to every scene's prompt at generation (core/prompt_build.py)
     *  -- a project-level choice, the same as negative. */
    get anchor() { return (project && project.anchor) || ""; },

    setAnchor(value) {
      if (!project) return;
      if (project.anchor === value) return;
      remember("anchor");
      project.anchor = value;
      scheduleSave();
      changed();
    },

    /** Text appended to every scene's prompt, when postfixEnabled is true. */
    get postfix() { return (project && project.postfix) || ""; },

    setPostfix(value) {
      if (!project) return;
      if (project.postfix === value) return;
      remember("postfix");
      project.postfix = value;
      scheduleSave();
      changed();
    },

    get postfixEnabled() { return project ? project.postfix_enabled !== false : true; },

    setPostfixEnabled(value) {
      if (!project) return;
      if (project.postfix_enabled === value) return;
      remember();
      project.postfix_enabled = value;
      scheduleSave();
      changed();
    },

    /** $name -> text, substituted into anchor/scene/postfix at generation.
     *  A list, not a dict: order is what the user set, and the whole list is
     *  replaced at once -- one row is typed at a time, but no row can be
     *  addressed by name alone while it is still being renamed. */
    get variables() { return (project && project.variables) || []; },

    setVariables(list) {
      if (!project) return;
      remember();
      project.variables = list;
      scheduleSave();
      changed();
    },

    /** The text of one scene. The prompt box on the main window edits this. */
    setText(id, text) { this.setScene(id, "text", text); },

    addScene() {
      if (!project) return null;
      // A new scene lands AFTER the selected one, not at the end: adding partway
      // through a timeline is how a scene gets inserted, and appending silently
      // would put it somewhere the user was not looking.
      remember();
      const at = project.scenes.findIndex((s) => s.id === selected);
      const scene = {
        id: newId(), text: "", result: null, length: null, rating: null,
        // Matching core's Scene dataclass shape exactly: the Inspector reads
        // scene.references unconditionally (a list to map over, never a
        // maybe-undefined field), and a scene born here has to look the same
        // as one that came back from the server.
        source_image: null, references: [], ...startsWith(project),
      };
      project.scenes.splice(at < 0 ? project.scenes.length : at + 1, 0, scene);
      selected = scene.id;                // you add a scene in order to fill it
      scheduleSave();
      changed();
      return scene;
    },

    removeScene(id) {
      if (!project || !sceneAt(id)) return;
      remember();
      const at = project.scenes.findIndex((s) => s.id === id);
      project.scenes.splice(at, 1);
      if (selected === id) {
        const next = project.scenes[at] || project.scenes[at - 1];
        selected = next ? next.id : null;
      }
      scheduleSave();
      changed();
    },

    move(id, by) {
      if (!project) return;
      const at = project.scenes.findIndex((s) => s.id === id);
      const to = at + by;
      if (at < 0 || to < 0 || to >= project.scenes.length) return;
      remember();
      const [scene] = project.scenes.splice(at, 1);
      project.scenes.splice(to, 0, scene);
      scheduleSave();
      changed();
    },

    /** One field of one scene. Everything a scene holds but its id goes through
     *  here, so there is one place that saves and one that says it changed. */
    setScene(id, key, value) {
      const scene = UNIT_FIELDS.includes(key) ? ownerOf(project, sceneAt(id)) : sceneAt(id);
      if (!scene || scene[key] === value) return;
      remember(key === "text" || key === "anchor" ? `${id}|${key}` : "");
      scene[key] = value;
      scheduleSave();
      changed();
    },

    /** Editor preferences that travel with the project (a new rental has an empty browser). */
    pref(key, fallback) { const s = project && project.editor_settings; return s && key in s ? s[key] : fallback; },
    setPref(key, value) {
      if (!project || this.pref(key) === value) return;
      (project.editor_settings ||= {})[key] = value;
      scheduleSave();
      changed();
    },

    /** Attach what a run produced to the scene it was started from. */
    setResult(id, result) { this.setScene(id, "result", result); },

    /** The media library id sizing this scene's generation, or null for none. */
    setSourceImage(id, mediaId) { this.setScene(id, "source_image", mediaId); },

    /** Media library ids, in order -- this scene's own reference images. */
    setReferences(id, mediaIds) { this.setScene(id, "references", mediaIds); },

    /**
     * The same, but for a run that may have finished after the user switched
     * to a DIFFERENT project. A run takes minutes and nothing stops someone
     * from opening another project while one is in flight -- `setResult`
     * alone would look the scene id up in whatever is open NOW, find nothing,
     * and drop the result with no trace: the GPU time spent, the image gone.
     */
    async setResultFor(projectId, sceneId, result) {
      if (project && project.id === projectId) {
        this.setResult(sceneId, result);
        return;
      }
      try {
        await elsewhere(projectId, (doc) => {
          const scene = (doc.scenes || []).find((s) => s.id === sceneId);
          if (!scene) return false; // the scene itself is gone -- nothing to attach this to
          scene.result = result;
          return true;
        });
      } catch (err) {
        if (onError) onError(err);
      }
    },

    /** What a run or a tool made goes into the open project. It is no step of Undo: every version one can step back or forward to gets it too,
     *  so taking back an edit never takes a finished video away. `fn(project, copy)`: `copy` is true for those other versions. */
    addMade(fn) {
      if (!project) return false;
      const here = fn(project, false);
      for (const at of [...past, ...future]) fn(at.project, true);          // also when its scene was removed: Undo brings the scene back with the result
      if (!here) return false;
      typed = { key: "", at: 0 };
      scheduleSave();
      changed();
      return true;
    },

    /** The same for a project that may not be the open one: a run finishes for the project it was started in, whatever is open by then. */
    async addMadeTo(projectId, fn) {
      if (project && project.id === projectId) return this.addMade(fn);
      return this.editFor(projectId, fn);
    },

    /** `edit(fn)` on a project that may not be the open one. The open project takes the normal edit; another is read, changed and saved. */
    async editFor(projectId, fn) {
      if (project && project.id === projectId) return this.edit(fn);
      if (!(await elsewhere(projectId, fn))) return false;
      if (onSaved) onSaved(projectId);
      return true;
    },

    /** Another window saved this project: take what it wrote, unless this window has edits of its own on their way. Without this the
     *  next save here would put its older copy back. The steps back belong to the older copy, so they go. */
    async catchUp(id) {
      const mine = generation, idle = () => mine === generation && project && project.id === id && !dirty && !saving;
      if (!idle() || gone === id) return false;
      let found;
      try { found = await read(id); } catch (err) {
        if (err.status !== 404 || mine !== generation || !project || project.id !== id) throw err;
        gone = id;                          // deleted there: said now, not after the next edit or a whole run
        if (onError) onError(err, true);
        changed();
        return false;
      }
      if (!idle() || found.updated_at === project.updated_at || JSON.stringify(found) === JSON.stringify(project)) return false;
      project = synced(found);
      if (!sceneAt(selected)) selected = (project.scenes || [])[0]?.id ?? null;
      forget();
      changed();
      return true;
    },

    /** Step back, or forward. True when something moved. */
    undo() { return step(past, future); },
    redo() { return step(future, past); },
    get canUndo() { return Boolean(project) && past.length > 0; },
    get canRedo() { return Boolean(project) && future.length > 0; },

    flush,
    /** For work that reads the saved project on the server: the edits are written, or this says that they could not be. */
    async stored() {
      await flush();
      if (project && gone !== project.id && saveFailed && dirty) throw new Error("The project could not be saved, so this was not started: it would use an older version. Check the connection and try again.");
    },
    /** The page is going away (reload, close): write what the autosave timer has not yet, in a request that outlives the page. */
    leave() { if (dirty && project) flush(project, true); },
    /** Whether closing the page now could lose the last edit: the last save did not arrive, or the project is too big for a request that outlives the page. */
    get atRisk() { return this.unsaved && (saveFailed || bytes(JSON.stringify(project)) >= KEEPALIVE); },
    /** The open project was deleted: nothing of it is written any more. */
    dropEdits() { dirty = false; saveFailed = false; if (timer) { clearTimeout(timer); timer = null; } },
    get unsaved() { return !this.gone && (dirty || Boolean(saving)); },
    /** The open project was deleted in another window. */
    get gone() { return Boolean(project) && gone === project.id; },
  };
}
