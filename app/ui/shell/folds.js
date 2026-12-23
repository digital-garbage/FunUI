// Which folded groups are open, remembered per project in this browser so a reload does not close (or open) them again.
// `scope()` names the project that is open now; a group nobody has touched falls back to its own default.
const KEY = "funui.folds";

let page = {};               // for a browser that stores nothing (a private window): lasts until the page is reloaded
const read = () => { try { return JSON.parse(localStorage.getItem(KEY)) || page; } catch { return page; } };

export function foldMemory(scope) {
  return {
    get: (id) => { const v = (read()[scope()] || {})[id]; return typeof v === "boolean" ? v : undefined; },
    set: (id, open) => {
      const all = read(), at = scope();
      if (!at) return;
      all[at] = { ...(all[at] || {}), [id]: Boolean(open) };
      page = all;
      try { localStorage.setItem(KEY, JSON.stringify(all)); } catch { /* nothing is stored here */ }
    },
  };
}
