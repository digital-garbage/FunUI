// Picking many tiles by pulling a rectangle over them.
import { el } from "./el.js";

const MOVED = 4;          // pixels before a press counts as a pull, so a click that shakes a little is still a click
const EDGE = 28;          // this close to the top or bottom edge the list scrolls along
const STEP = 14;          // the most it scrolls per frame

function scrollerOf(node) {
  for (let n = node; n && n !== document.body; n = n.parentElement) if (/auto|scroll/.test(getComputedStyle(n).overflowY)) return n;
  return null;
}

/**
 * sweep(area, { cells, onStart, onSweep }): `cells()` gives [id, element] pairs inside `area`.
 * onSweep(ids) is called whenever the tiles under the rectangle change. The pull may start in the empty space below the tiles too.
 * Returns a function that turns it off. Touch keeps scrolling the list.
 */
export function sweep(area, { cells, onStart, onSweep } = {}) {
  const scroller = scrollerOf(area), from = scroller || area;
  let pull = null;

  // The tiles' places are kept relative to the area, so scrolling during the pull changes nothing about them.
  const at = (e) => { const r = area.getBoundingClientRect(); return { x: Math.min(Math.max(e.clientX - r.left, 0), r.width), y: Math.min(Math.max(e.clientY - r.top, 0), r.height) }; };

  function down(e) {
    if (e.button !== 0 || e.pointerType === "touch" || pull) return;
    if (!area.contains(e.target) && (e.clientY < area.getBoundingClientRect().top || (e.target.closest && e.target.closest("button, input, select, textarea, a")))) return;
    // the scroll bar is pulled, not the rectangle
    if (scroller && e.clientX > scroller.getBoundingClientRect().left + scroller.clientLeft + scroller.clientWidth && scroller.clientWidth) return;
    pull = { start: at(e), x: e.clientX, y: e.clientY, last: e, box: null, key: "" };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  function begin() {
    const r = area.getBoundingClientRect();
    pull.cells = cells().map(([id, node]) => { const c = node.getBoundingClientRect(); return { id, l: c.left - r.left, t: c.top - r.top, r: c.right - r.left, b: c.bottom - r.top }; });
    pull.box = el("div", { cls: "cx-sweep", attrs: { "aria-hidden": "true" } });
    area.append(pull.box);
    if (onStart) onStart();
    pull.frame = window.requestAnimationFrame(along);
  }

  function move(e) {
    pull.last = e;
    if (!pull.box) { if (Math.hypot(e.clientX - pull.x, e.clientY - pull.y) < MOVED) return; begin(); }
    show();
  }

  function show() {
    const now = at(pull.last), s = pull.start;
    const l = Math.min(s.x, now.x), t = Math.min(s.y, now.y), r = Math.max(s.x, now.x), b = Math.max(s.y, now.y);
    Object.assign(pull.box.style, { left: `${l}px`, top: `${t}px`, width: `${r - l}px`, height: `${b - t}px` });
    const under = pull.cells.filter((c) => c.l < r && c.r > l && c.t < b && c.b > t).map((c) => c.id), key = under.join("\n");
    if (key === pull.key) return;
    pull.key = key;
    if (onSweep) onSweep(under);
  }

  function along() {
    if (!pull) return;
    if (scroller) {
      const r = scroller.getBoundingClientRect(), y = pull.last.clientY;
      const past = y < r.top + EDGE ? y - r.top - EDGE : y > r.bottom - EDGE ? y - r.bottom + EDGE : 0;
      if (past) { const was = scroller.scrollTop; scroller.scrollTop += Math.max(-STEP, Math.min(STEP, past / 2)); if (scroller.scrollTop !== was) show(); }
    }
    pull.frame = window.requestAnimationFrame(along);
  }

  function end() {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    window.removeEventListener("pointercancel", up);
    if (!pull) return false;
    const pulled = Boolean(pull.box);
    if (pulled) { window.cancelAnimationFrame(pull.frame); pull.box.remove(); }
    pull = null;
    return pulled;
  }

  function up() {
    if (!end()) return;
    // The browser sends a click after the pull: it is not a click on the tile it ended over.
    const eat = (e) => { e.stopPropagation(); e.preventDefault(); };
    window.addEventListener("click", eat, { capture: true, once: true });
    setTimeout(() => window.removeEventListener("click", eat, { capture: true }), 0);
  }

  const still = (e) => { if (area.contains(e.target)) e.preventDefault(); };       // no dragging a tile away and no marking of text meanwhile
  from.addEventListener("pointerdown", down);
  from.addEventListener("mousedown", still);
  area.addEventListener("dragstart", still, true);
  return () => {
    end();
    from.removeEventListener("pointerdown", down);
    from.removeEventListener("mousedown", still);
    area.removeEventListener("dragstart", still, true);
  };
}
