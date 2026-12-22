// Taking back changes of the pipeline one at a time, newest first, wherever they were made (Models & Pipeline, the Sampler, the project panel).
// Each step keeps the pipeline as it was before it, and what changed, so it can be named.
const clone = (v) => JSON.parse(JSON.stringify(v));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const blob = (v) => typeof v === "string" && /^\s*\{/.test(v);          // every module setting travels as one text on one slot: compared by itself below
const MOST = 100;
const TOGETHER = 700;          // a slider pulled over a few values is one change, not one per value

/** What is different between two looks at the pipeline: [{ module | slot, name, was, now }]. */
export function changesBetween(before, after) {
  const out = [];
  const offOf = (v) => new Set(Array.isArray((v._off || {}).modules) ? v._off.modules : []);
  const a = offOf(before.values), b = offOf(after.values);
  for (const id of new Set([...a, ...b])) if (a.has(id) !== b.has(id)) out.push({ module: id, name: "enabled", was: !a.has(id), now: !b.has(id) });
  for (const key of ["all", "camera", "guidance"]) {
    const was = Boolean((before.values._off || {})[key]), now = Boolean((after.values._off || {})[key]);
    if (was !== now) out.push({ module: "_off", name: key, was, now });
  }
  for (const [id, own] of Object.entries(after.values)) for (const [name, now] of Object.entries(id === "_off" ? {} : own || {})) {
    const old = before.values[id];
    if (old && name in old && !same(old[name], now)) out.push({ module: id, name, was: old[name], now });       // a module that has only just come in brings its defaults: nobody changed those
  }
  const slots = new Map(before.snap.slots.map((s) => [s.id, s]));
  for (const s of after.snap.slots) {
    const old = slots.get(s.id);
    slots.delete(s.id);
    if (!old || old.node !== s.node) { out.push({ slot: s.id, name: "", was: null, now: null }); continue; }
    for (const name of new Set([...Object.keys(old.inputs || {}), ...Object.keys(s.inputs || {})])) {
      const was = (old.inputs || {})[name], now = (s.inputs || {})[name];
      if (same(was, now) || (blob(was) || blob(now)) || (was === undefined && old.inputs)) continue;       // a value filled in where there was none is the default being written down
      out.push({ slot: s.id, name, was, now });
    }
  }
  for (const id of slots.keys()) out.push({ slot: id, name: "", was: null, now: null });
  return out;
}

export function createPipelineHistory({ pipeline, projectId = () => null, now = () => Date.now() }) {
  const steps = [], heard = new Set();
  let base = null, owner = null, quiet = 0, going = false, bundle = null;
  const look = () => { const snap = pipeline.snapshot(); return snap && { snap, values: clone(pipeline.currentValues()) }; };
  const say = () => heard.forEach((fn) => { try { fn(); } catch (err) { console.error(err); } });
  const push = (step) => { steps.push(step); if (steps.length > MOST) steps.shift(); say(); };

  function hear(_slots, kind) {
    const next = look();
    if (!next) return;
    if (!base || projectId() !== owner) { base = next; owner = projectId(); if (steps.length) { steps.length = 0; say(); } return; }
    const before = base, changes = changesBetween(before, next);
    base = next;
    if (!changes.length) return;
    if (kind === "load") { steps.length = 0; return say(); }          // another pipeline was put in: the steps belong to the one before
    if (quiet || going) return;
    const last = steps[steps.length - 1];
    if (bundle) { if (bundle.step) bundle.step.changes = changesBetween(bundle.step.before, next); else push(bundle.step = { before, changes, at: now() }); return; }
    if (last && last.before && changes.length === 1 && last.changes.length === 1 && now() - last.at < TOGETHER
      && ["module", "slot", "name"].every((k) => last.changes[0][k] === changes[0][k])) { last.changes[0].now = changes[0].now; last.at = now(); return say(); }
    push({ before, changes, at: now() });
  }
  pipeline.subscribe(hear);

  return {
    get size() { return steps.length; },
    /** The change the next undo takes back: { changes }, or null. */
    last: () => steps[steps.length - 1] || null,
    on: (fn) => { heard.add(fn); return () => heard.delete(fn); },
    /** Everything `make` changes counts as one step. `also` = { changes, undo }: a value kept elsewhere that changes with it (the project's size). */
    async together(make, also = null) {
      const mine = bundle || (bundle = { step: null }), outer = mine.used;
      mine.used = true;
      try { return await make(); } finally {
        if (!outer) bundle = null;
        if (also) { if (mine.step) mine.step.also = also.undo; else push({ changes: also.changes, also: also.undo, at: 0 }); }
      }
    },
    /** What `make` changes is not the person's own change, so it is no step. */
    async quietly(make) { quiet += 1; try { return await make(); } finally { quiet -= 1; } },
    /** Takes the newest change back. -> "" or why it could not. */
    async undo() {
      const step = steps[steps.length - 1];
      if (!step || going) return "";
      going = true;
      try {
        if (step.before) {
          const r = await pipeline.restore(step.before.snap);
          if (r && r.refused && r.refused.length) return String(r.refused[0]);
          base = look() || base;
        }
        if (step.also) await step.also();
        steps.splice(steps.indexOf(step), 1);
        return "";
      } finally { going = false; say(); }
    },
  };
}
