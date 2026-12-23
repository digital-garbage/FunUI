// Two windows changed one project: both sets of changes are kept. `base` is what both started from. Where both changed the very same
// value, `mine` stands: it is the one on the screen of the person who is typing.

const plain = (x) => Boolean(x) && typeof x === "object" && !Array.isArray(x);
/** Whether two values say the same, whatever order their fields were written in. */
function same(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => same(x, b[i]));
  if (!plain(a) || !plain(b)) return false;
  const keys = Object.keys(a).filter((k) => a[k] !== undefined);
  return keys.length === Object.keys(b).filter((k) => b[k] !== undefined).length && keys.every((k) => same(a[k], b[k]));
}
/** What tells one entry of a list from another: its id, its file (a take: the video it plays) or its name. */
const nameOf = (x) => (plain(x) ? x.id ?? x.filename ?? (plain(x.media) && x.media.filename ? `${x.media.type}/${x.media.subfolder}/${x.media.filename}` : null) ?? x.name ?? JSON.stringify(x) : typeof x === "string" ? x : null);
/** A setting that is an object written as text (the values of all modules travel as one), or null. */
function written(x) {
  if (typeof x !== "string" || x[0] !== "{") return null;
  try { const v = JSON.parse(x); return plain(v) ? v : null; } catch { return null; }
}

/** The entries of a list by name, or null when they cannot be told apart (numbers, or two of one name). */
function named(list) {
  if (!Array.isArray(list)) return null;
  const out = new Map();
  for (const x of list) {
    const k = nameOf(x);
    if (k === null || out.has(k)) return null;
    out.set(k, x);
  }
  return out;
}

function lists(base, mine, theirs) {
  const order = (m) => [...m.keys()];
  // Who moved, added or removed something leads the order; the other side's new entries go behind the one they stood behind.
  const [lead, other] = same(order(base), order(mine)) ? [theirs, mine] : [mine, theirs];
  const out = new Map();
  const put = (k) => {
    const [b, m, t] = [base.get(k), mine.get(k), theirs.get(k)];
    if (base.has(k) && !(mine.has(k) && theirs.has(k))) {        // removed on one side: gone, unless the other side worked on it since
      const kept = mine.has(k) ? m : t;
      return kept !== undefined && !same(kept, b) ? kept : undefined;
    }
    return merge(b, m, t);
  };
  for (const k of lead.keys()) { const v = put(k); if (v !== undefined) out.set(k, v); }
  const after = order(other);
  let result = [...out.entries()];
  after.forEach((k, i) => {
    if (lead.has(k)) return;
    const v = put(k);
    if (v === undefined) return;
    const before = after.slice(0, i).reverse().find((n) => result.some(([r]) => r === n));
    result.splice(before === undefined ? 0 : result.findIndex(([r]) => r === before) + 1, 0, [k, v]);
  });
  return result.map(([, v]) => v);
}

export function merge(base, mine, theirs) {
  if (same(mine, base)) return theirs;
  if (same(theirs, base) || same(mine, theirs)) return mine;
  if (plain(mine) && plain(theirs)) {
    const from = plain(base) ? base : {}, out = {};
    for (const k of new Set([...Object.keys(mine), ...Object.keys(theirs)])) {
      const v = merge(from[k], mine[k], theirs[k]);
      if (v !== undefined) out[k] = v;
    }
    return out;
  }
  const texts = [written(mine), written(theirs)];
  if (texts.every(Boolean)) return JSON.stringify(merge(written(base) || {}, ...texts));
  const parts = [named(base || []), named(mine), named(theirs)];
  if (parts.every(Boolean)) return lists(...parts);
  return mine === undefined ? theirs : mine;
}
