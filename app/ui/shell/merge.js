// Two windows changed one project: both sets of changes are kept. `base` is what both started from. Where both changed the very same
// value, `mine` stands: it is the one on the screen of the person who is typing.

const same = (a, b) => a === b || JSON.stringify(a) === JSON.stringify(b);
const plain = (x) => Boolean(x) && typeof x === "object" && !Array.isArray(x);
const nameOf = (x) => (plain(x) ? x.id ?? x.filename ?? x.name ?? JSON.stringify(x) : typeof x === "string" ? x : null);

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
  const parts = [named(base || []), named(mine), named(theirs)];
  if (parts.every(Boolean)) return lists(...parts);
  return mine === undefined ? theirs : mine;
}
