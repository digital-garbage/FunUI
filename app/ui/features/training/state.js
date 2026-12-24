// What the Training window shares between its steps: which set is open, the set itself, and saving it.
// A caption edited on screen is the truth: the server's copy follows a moment later, and tagger results are merged in by the window, not written behind its back.

const SAVE_AFTER = 600;
const KEEPALIVE = 60000;          // bytes: browsers refuse a request that outlives its page over 64 KiB

export const LABEL_WORDS = { own: "Your media", liked: "Liked", disliked: "Disliked", bad_composition: "Bad composition", bad_image: "Bad image" };
export const LABEL_TONES = { own: "neutral", liked: "good", disliked: "bad", bad_composition: "bad", bad_image: "bad" };

/** A picture to show for an item: the bin's thumbnail, or the output file's still. */
export function stillOf(item) {
  const s = item.src;
  if (s.kind === "bin") return `/fun/api/media/${encodeURIComponent(s.id)}/thumb`;
  const q = `filename=${encodeURIComponent(s.filename)}&subfolder=${encodeURIComponent(s.subfolder || "")}&type=${encodeURIComponent(s.type || "output")}`;
  return item.media_kind === "video" ? `/fun/api/m/render/poster?${q}` : `/view?${q}`;
}

/** The key a source has on the server (store.src_key). */
export const srcKey = (src) => (src.kind === "bin" ? `bin:${src.id}` : `${src.type || "output"}:${src.subfolder || ""}/${src.filename}`);
/** What a result is called: its project and how its prompt begins. Its file is named by a long code nobody can recognise. */
export const nameOfResult = (project, prompt) => { const words = String(prompt || "").trim(); return [String(project || "").trim(), words.length > 48 ? `${words.slice(0, 48).trim()}…` : words].filter(Boolean).join(": ") || "Result"; };
/** The name of an item of a set; one that was added under such a code is called by its caption. */
export const nameOfItem = (item) => { const name = item.name || item.src.filename || item.src.id || ""; return /^[0-9a-f]{32,}(?![0-9a-z])/i.test(name) ? nameOfResult("", item.caption) : name; };
/** Whether a training is open: running, waiting between steps, or paused. */
export const runIsOpen = (run) => run.active || ["paused", "previewing"].includes(run.state);
/** "124 frames, 24 fps" for a clip whose numbers are known, else "". */
export const clipWords = (info) => (info ? `${info.frames} f · ${info.fps} fps` : "");

export function makeSession(api) {
  const listeners = new Set();
  const s = { name: "", doc: null, sets: [], error: "", saving: false, state: null };
  let timer = null, queued = null, sending = null;

  const emit = () => listeners.forEach((f) => f());
  s.on = (f) => { listeners.add(f); return () => listeners.delete(f); };
  s.emit = emit;

  const small = (doc) => new Blob([JSON.stringify(doc)]).size < KEEPALIVE;
  async function push(leaving) {
    if (!queued) return;
    const { name, doc } = queued;
    queued = null;
    const mine = sending = { name, doc };
    const was = s.error;
    s.saving = true;
    try { await api.trainSaveSet(name, doc, leaving === true && small(doc)); s.error = ""; } catch (err) {
      s.error = `Could not save the set: ${err.message}`;
      if (!(err.status >= 400 && err.status < 500)) queued = queued || { name, doc };       // nothing was refused, it only did not arrive: the next save takes it along
    }
    s.saving = false;
    if (sending === mine) sending = null;
    if (s.error !== was) emit();                    // a saved edit changes nothing on screen; redrawing would take the cursor out of the box being typed in
  }
  /** The page is closing: what is not saved yet goes now. -> true when that needs the page a moment longer, because the set is big. */
  s.leave = () => {
    queued = queued || sending;                      // a save still on its way ends with the page, so it goes again
    const doc = queued && queued.doc; 
    clearTimeout(timer);
    push(true);
    return Boolean(doc) && !small(doc);
  };
  s.flush = async () => { clearTimeout(timer); timer = null; await push(); };
  /** For work that reads the saved set on the server: the edits are written, or this says that they could not be. */
  s.stored = async () => { await s.flush(); if (queued) throw new Error("The training set could not be saved, so this was not started: it would use an older version. Check the connection and try again."); };
  /** Change the open set in place and save it soon. Does not redraw: the controls on screen already show the edit. */
  s.edit = (change) => {
    if (!s.doc) return;
    change(s.doc);
    queued = { name: s.name, doc: s.doc };
    clearTimeout(timer);
    timer = setTimeout(push, SAVE_AFTER);
  };
  /** Change the set of that name and save it now, whichever set is open. */
  s.editSet = async (name, change) => {
    if (name === s.name && s.doc) { s.edit(change); await s.flush(); return; }
    const doc = await api.trainSet(name);
    change(doc);
    await api.trainSaveSet(name, doc);
  };
  s.refresh = async () => {
    try { s.sets = (await api.trainSets()).sets || []; s.error = ""; } catch (err) { s.error = err.message; }
    emit();
  };
  s.open = async (name) => {
    await s.flush();
    if (queued) { emit(); return; }                  // the open set still holds an edit that is saved nowhere: it stays open, and the line above it says why
    s.name = name || "";
    s.doc = null;
    if (name) {
      try { const doc = await api.trainSet(name); if (s.name !== name) return; s.doc = doc; s.error = ""; } catch (err) { if (s.name !== name) return; s.error = err.message; s.name = ""; }          // another set was opened meanwhile: this answer is not its
    }
    emit();
  };
  /** Take the server's version of the open set (after it changed there). */
  s.reload = async () => { await s.flush(); if (s.name && !queued) { const name = s.name; try { const doc = await api.trainSet(name); if (s.name === name && !queued) s.doc = doc; } catch (err) { if (s.name === name) s.error = err.message; } } await s.refresh(); };
  s.add = async (entries) => {
    if (!s.name) throw new Error("Make or pick a set first.");
    await s.stored();
    const name = s.name, had = new Set(((s.doc || {}).items || []).map((i) => i.id)), out = await api.trainAdd(name, entries);
    if (s.name === name && s.doc && (queued || sending)) s.edit((doc) => doc.items.push(...out.set.items.filter((i) => !had.has(i.id))));          // edited meanwhile: the edit and what was added both stay
    else if (s.name === name) s.doc = out.set;
    await s.refresh();
    return out.added;
  };
  s.create = async (name) => { await api.trainCreateSet(name); await s.refresh(); await s.open(name); };
  s.remove = async () => { if (s.name) { await api.trainDeleteSet(s.name); } clearTimeout(timer); queued = null; await s.open(""); await s.refresh(); };
  s.counts = () => {
    const out = {};
    for (const item of (s.doc && s.doc.items) || []) out[item.label] = (out[item.label] || 0) + 1;
    return out;
  };
  return s;
}
