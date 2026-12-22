// Radial pickers: the full wheel, and the half wheel pinned to a screen edge.
//
// Nothing in v4 resembles these. They are for the handful of choices made over
// and over during editing, where a menu costs a read-and-aim every time: press,
// flick toward the wedge you already know the position of, release. The muscle
// memory is the feature -- the same choice always lives at the same angle.
//
// One GEOMETRY object per variant drives the drawn wedges, the label placement,
// the hub and the hit test, so what you see and what you can hit cannot drift
// apart.

import { define } from "../internals/register.js";
import { el, svg } from "../internals/el.js";
import { glyphNode } from "../internals/icons.js";
import { mount, unmount } from "../internals/portal.js";
import { claimFor } from "../internals/zlayer.js";
import { push } from "../internals/dismiss.js";

const MIN = 1;
const MAX = 12;

/** The full circle, opened wherever the pointer is. */
export const FULL = {
  size: 240,
  rIn: 42, rOut: 117, rLabel: 80,
  hub: { r: 42, x: 0, y: 0 },
};

/**
 * Half a circle, centred ON an edge.
 *
 * The hub is pushed inward by its own radius so it sits fully on screen -- a hub
 * centred on the edge is sliced in half by it, and half a cancel target is not
 * a target. Everything else is sized around that: the wedges start beyond the
 * hub so the two never overlap.
 */
export const HALF = {
  size: 300,
  rIn: 84, rOut: 147, rLabel: 115,
  hub: { r: 40, x: 0, y: 0 },              // x/y filled in per edge, below
};

// Which half faces inward from each edge, where a panel pinned there sits, and
// which way "inward" points. An edge panel opens AWAY from its edge, which is
// the whole reason it works with a thumb: the arc lands where the thumb is.
export const EDGES = {
  right:  { startDeg: 180, spanDeg: 180, inward: [-1, 0], anchor: (w, h, at) => [w, at ?? h / 2] },
  left:   { startDeg: 0,   spanDeg: 180, inward: [1, 0],  anchor: (w, h, at) => [0, at ?? h / 2] },
  bottom: { startDeg: 270, spanDeg: 180, inward: [0, -1], anchor: (w, h, at) => [at ?? w / 2, h] },
  top:    { startDeg: 90,  spanDeg: 180, inward: [0, 1],  anchor: (w, h, at) => [at ?? w / 2, 0] },
};

//: A wheel keeps this far from the edges of the window.
const EDGE_GAP = 6;
/** `at`, moved just enough that `radius` around it stays inside a window of this length (the middle when it is too small for that). */
const within = (at, radius, length) => {
  const least = radius + EDGE_GAP;
  return length < least * 2 ? length / 2 : Math.min(Math.max(at, least), length - least);
};

const point = (cx, cy, radius, degrees) => {
  const rad = (degrees - 90) * (Math.PI / 180);
  return [cx + Math.cos(rad) * radius, cy + Math.sin(rad) * radius];
};

/**
 * Which sector of an arc a point falls in; -1 for the hub or anywhere off the
 * ring.
 *
 * Angles run clockwise from straight up, so 0 is 12 o'clock and the arrangement
 * matches how people describe it ("the one at the top"). Everything radial goes
 * through here, so a full wheel and an edge panel cannot disagree about which
 * item a direction means.
 *
 * The bounds matter as much as the angle: the lit wedge IS the region that
 * picks the item, so a pointer beyond the rim -- or over the hub -- is pointing
 * at nothing, and highlighting an item there would promise a pick that release
 * would not deliver.
 */
export function sectorInArc(dx, dy, count, {
  startDeg = 0, spanDeg = 360,
  rIn = FULL.rIn, rOut = FULL.rOut,
  hubX = 0, hubY = 0, hubR = rIn,
  bounded = true,
} = {}) {
  if (Math.hypot(dx - hubX, dy - hubY) < hubR) return -1;      // over the hub: cancel
  const distance = Math.hypot(dx, dy);
  if (bounded && (distance < rIn || distance > rOut)) return -1;

  const angle = ((Math.atan2(dx, -dy) * 180) / Math.PI + 360) % 360;
  const rel = (angle - startDeg + 720) % 360;
  if (rel > spanDeg) return -1;                                 // outside a partial arc
  return Math.min(Math.floor(rel / (spanDeg / count)), count - 1);
}

/** The full circle: item 0 centred at the top. */
export function sectorAt(dx, dy, count, deadZone = FULL.hub.r) {
  return sectorInArc(dx, dy, count, {
    startDeg: -(360 / count) / 2, spanDeg: 360,
    rIn: deadZone, rOut: FULL.rOut, hubR: deadZone,
  });
}

/**
 * An annular wedge: the actual area that picks this item.
 *
 * Highlighting the wedge rather than a box around the label is what makes the
 * target legible -- the lit shape IS the region your pointer has to be in, so
 * aiming stops being a guess about where one item's zone ends.
 */
export function wedgePath(index, count, geo = {}) {
  const {
    size = FULL.size, rIn = FULL.rIn, rOut = FULL.rOut,
    startDeg = -(360 / count) / 2, spanDeg = 360,
  } = geo;
  const cx = size / 2;
  const cy = size / 2;
  const slice = spanDeg / count;
  const start = startDeg + index * slice;
  const end = start + Math.min(slice, 359.9);          // a full turn has no arc to draw: it starts where it ends
  const largeArc = slice > 180 ? 1 : 0;

  const [x1, y1] = point(cx, cy, rOut, start);
  const [x2, y2] = point(cx, cy, rOut, end);
  const [x3, y3] = point(cx, cy, rIn, end);
  const [x4, y4] = point(cx, cy, rIn, start);

  const f = (n) => Number(n.toFixed(2));
  return `M ${f(x1)} ${f(y1)} A ${rOut} ${rOut} 0 ${largeArc} 1 ${f(x2)} ${f(y2)} ` +
         `L ${f(x3)} ${f(y3)} A ${rIn} ${rIn} 0 ${largeArc} 0 ${f(x4)} ${f(y4)} Z`;
}

/**
 * Every shape a label can take: for each number of lines, the narrowest box that
 * holds it, without ever breaking a word. `words` are widths in px. Fewest
 * lines first.
 */
export function labelShapes(words, { space = 3, line = 12, icon = 0 } = {}) {
  const shapes = [];
  for (let lines = 1; lines <= words.length; lines += 1) {
    const need = (from, left) => {                      // the narrowest width that puts words[from...] on `left` lines
      let width = 0, best = Infinity;
      for (let to = from; to < words.length; to += 1) {
        width += words[to] + (to > from ? space : 0);
        if (to === words.length - 1) best = Math.min(best, width);
        else if (left > 1) best = Math.min(best, Math.max(width, need(to + 1, left - 1)));
      }
      return best;
    };
    const w = need(0, lines);
    if (!shapes.length || w < shapes[shapes.length - 1].w) shapes.push({ w, h: icon + lines * line, lines });
  }
  return shapes;
}

/** Whether a box centred at `r` in the direction `deg` stays inside its own wedge, `pad` px clear of every edge of it. */
export function fitsWedge({ w, h }, { deg, r, slice, rIn, rOut, pad = 0 }) {
  const [cx, cy] = point(0, 0, r, deg);
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => [cx + (sx * w) / 2, cy + (sy * h) / 2]);
  if (corners.some(([x, y]) => Math.hypot(x, y) > rOut - pad)) return false;
  const nearest = Math.hypot(Math.max(Math.abs(cx) - w / 2, 0), Math.max(Math.abs(cy) - h / 2, 0));
  if (nearest < rIn + pad) return false;
  if (slice > 180) return true;                          // one item: the whole ring is its wedge
  const [sx, sy] = point(0, 0, 1, deg - slice / 2), [ex, ey] = point(0, 0, 1, deg + slice / 2);
  return corners.every(([x, y]) => sx * y - sy * x >= pad && x * ey - y * ex >= pad);
}

/**
 * The smallest wheel on which every label sits inside its own wedge.
 *
 * `labels` holds the shapes of each label (labelShapes). -> { rOut, rLabel,
 * picks } with the chosen shape per item, or null when nothing up to `cap`
 * (what the window has room for) is big enough.
 */
export function fitWheel(labels, { startDeg, spanDeg, rIn, rOut, cap, pad = 5 }) {
  const slice = spanDeg / labels.length;
  const choose = (r, out) => {
    const picks = [];
    for (let i = 0; i < labels.length; i += 1) {
      const deg = startDeg + slice * (i + 0.5);
      const shape = labels[i].find((s) => fitsWedge(s, { deg, r, slice, rIn, rOut: out, pad }));
      if (!shape) return null;
      picks.push(shape);
    }
    return picks;
  };
  for (let out = Math.min(rOut, cap); out <= cap; out += 3) {
    const found = [];
    for (let r = rIn + pad; r < out; r += 3) { const picks = choose(r, out); if (picks) found.push({ r, picks }); }
    if (found.length) { const mid = found[found.length >> 1]; return { rOut: out, rLabel: mid.r, picks: mid.picks }; }
  }
  return null;
}

/** Widths of the words of each label, and the heights of an icon and a line, read from the page in one go. */
function measure(node, items) {
  const row = el("div", { cls: "cx-wheel-measure", attrs: { "aria-hidden": "true" } });
  const word = (text) => { const span = el("span", { text }); row.append(span); return span; };
  const spans = items.map((item) => String(item.label).split(/\s+/).filter(Boolean).map(word));
  const icon = el("span", { cls: "cx-wheel-icon", children: glyphNode("close", "cx-btn-icon") });
  row.append(icon);
  node.append(row);
  const wide = (span) => (span.offsetWidth ? span.offsetWidth + 1 : span.textContent.length * 6);      // no layout (a test page): a guess
  const read = { words: spans.map((list) => list.map(wide)), line: spans[0]?.[0]?.offsetHeight || 12, icon: (icon.offsetHeight || 18) + 4 };
  row.remove();
  return read;
}

function buildWheel({ items, onPick, onClose, base, room, recentre, cancelOnCentre, cls, hubText }) {
  if (items.length < MIN || items.length > MAX) {
    throw new RangeError(`A picker takes ${MIN}-${MAX} items; got ${items.length}. More than that and nobody can aim.`);
  }

  // Filled in by layout(): the drawn wheel, the labels and the hit test all read this one object.
  const geo = { ...base };
  const centre = { x: 0, y: 0 };
  const opened = recentre(base.rOut);                   // where it was asked to open, before it is moved to fit the window

  const node = el("div", { cls, attrs: { role: "menu", "aria-label": "Quick pick" } });
  const layer = claimFor("popover", node);

  let active = -1;

  // The wedges are drawn behind the labels, so the highlight is the pickable
  // region itself rather than a box around some text.
  const canvas = svg("svg", { class: "cx-wheel-canvas", "aria-hidden": "true" });
  const shapes = items.map(() => {
    const path = svg("path", { class: "cx-wheel-wedge" });
    canvas.append(path);
    return path;
  });
  node.append(canvas);

  const wedges = items.map((item, i) => {
    const wedge = el("button", {
      cls: ["cx-wheel-item", "cx-focusable"],
      attrs: { type: "button", role: "menuitem", "aria-label": item.label },       // no tooltip: it would repeat the label and cover the neighbours
      children: [
        item.icon ? glyphNode(item.icon, "cx-wheel-icon") : null,
        el("span", { cls: "cx-wheel-label", text: item.label }),
      ].filter(Boolean),
    });
    wedge.addEventListener("click", () => commit(i));
    node.append(wedge);
    return wedge;
  });

  // A glyph, not a sentence: the hub is small and round, and wrapped text in a
  // circle reads badly at any size. The label survives as the accessible name.
  const hub = el("div", {
    cls: "cx-wheel-hub",
    attrs: cancelOnCentre ? { role: "img", "aria-label": hubText, title: hubText } : { "aria-hidden": "true" },
    children: cancelOnCentre ? el("span", { cls: "cx-wheel-hub-glyph", children: glyphNode("close", "cx-btn-icon") }) : null,
  });
  const hubName = el("span", { cls: "cx-wheel-hub-name", attrs: { "aria-hidden": "true" } });
  hub.append(hubName);
  if (cancelOnCentre) hub.addEventListener("click", () => commit(-1));      // the cross is a button too, not only a release target
  node.append(hub);

  let sizes = null, compact = false;

  // As big as the labels need, never bigger than the window. In a window too
  // small for the names the wheel shows the icons, and the middle names the one
  // that is pointed at.
  function layout() {
    if (!sizes) sizes = measure(node, items);
    const cap = Math.max(room(), geo.rIn + 24);
    const fit = fitWheel(sizes.words.map((words, i) => labelShapes(words, { line: sizes.line, icon: items[i].icon ? sizes.icon : 0 })), { ...geo, rOut: base.rOut, cap });
    compact = !fit;
    geo.rOut = fit ? fit.rOut : Math.min(cap, Math.max(base.rOut, Math.round(items.length * 13 * (360 / geo.spanDeg))));
    geo.rLabel = fit ? fit.rLabel : (geo.rIn + geo.rOut) / 2;
    geo.size = (geo.rOut + 3) * 2;
    const { size } = geo, slice = geo.spanDeg / items.length;
    Object.assign(centre, recentre(geo.rOut + 3));
    node.classList.toggle("cx-wheel-compact", compact);
    node.style.width = `${size}px`;
    node.style.height = `${size}px`;
    node.style.left = `${centre.x - size / 2}px`;
    node.style.top = `${centre.y - size / 2}px`;
    canvas.setAttribute("viewBox", `0 0 ${size} ${size}`);
    canvas.setAttribute("width", size);
    canvas.setAttribute("height", size);
    shapes.forEach((path, i) => path.setAttribute("d", wedgePath(i, items.length, geo)));
    // Placed on a circle rather than drawn as a pie slice: a round label that
    // stays upright is far easier to read than text bent around a wedge.
    wedges.forEach((wedge, i) => {
      const [lx, ly] = point(size / 2, size / 2, geo.rLabel, geo.startDeg + slice * (i + 0.5));
      wedge.style.left = `${lx}px`;
      wedge.style.top = `${ly}px`;
      wedge.style.width = fit ? `${Math.ceil(fit.picks[i].w)}px` : "";
    });
    hub.style.width = `${geo.hub.r * 2}px`;
    hub.style.height = `${geo.hub.r * 2}px`;
    hub.style.left = `${size / 2 + geo.hub.x}px`;
    hub.style.top = `${size / 2 + geo.hub.y}px`;
  }

  function highlight(index) {
    active = index;
    hubName.textContent = compact && index >= 0 ? items[index].label : "";
    hub.classList.toggle("cx-named", Boolean(hubName.textContent));
    wedges.forEach((w, i) => w.classList.toggle("cx-on", i === index));
    shapes.forEach((sh, i) => sh.classList.toggle("cx-on", i === index));
    hub.classList.toggle("cx-on", index === -1);
  }

  function commit(index) {
    if (index >= 0 && items[index] && onPick) onPick(items[index]);
    handle.close(index >= 0 ? "picked" : "cancelled");
  }

  // Press-and-flick: the pointer never has to land on the item, only point at
  // it, which is what makes this faster than a menu.
  //
  // `armed` exists because the click that OPENS the wheel also delivers a
  // pointerup to this listener, at wherever the opening control happened to be
  // -- which committed whatever wedge that direction pointed at, instantly.
  // Requiring a pointermove first means a release only counts once the pointer
  // has actually gone somewhere. A wheel moved in from the window's edge opens
  // with the pointer already on a wedge, so there a twitch does not count.
  let armed = false;

  const at = (event) => sectorInArc(
    event.clientX - centre.x, event.clientY - centre.y, items.length,
    { ...geo, hubX: geo.hub.x, hubY: geo.hub.y, hubR: cancelOnCentre ? geo.hub.r : 0 });

  const onMove = (event) => {
    const moved = opened.x !== centre.x || opened.y !== centre.y;
    if (!armed && moved && Math.hypot(event.clientX - opened.x, event.clientY - opened.y) < 8) return;
    armed = true;
    highlight(at(event));
  };
  const onUp = (event) => {
    if (!armed) return;
    armed = false;
    const index = at(event);
    if (index >= 0) commit(index);
    else if (cancelOnCentre && Math.hypot(event.clientX - centre.x - geo.hub.x, event.clientY - centre.y - geo.hub.y) < geo.hub.r) commit(-1);       // let go over the cross
  };

  // An edge panel is pinned to an edge, so the edge moving is the one thing it
  // must follow. Without this it keeps the pixel position it opened at and
  // drifts into the middle of the window on a resize.
  const onResize = () => layout();
  window.addEventListener("resize", onResize);
  // visualViewport covers what window.resize misses: pinch-zoom, and mobile
  // browser chrome sliding in and out, both of which move the edge without
  // changing innerWidth.
  window.visualViewport?.addEventListener("resize", onResize);

  const onKeyDown = (event) => {
    const n = items.length;
    if (/^[1-9]$/.test(event.key)) {
      const i = Number(event.key) - 1;
      if (i < n) { event.preventDefault(); commit(i); }
    } else if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      event.preventDefault(); highlight(((active < 0 ? -1 : active) + 1 + n) % n);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      event.preventDefault(); highlight(((active < 0 ? 1 : active) - 1 + n) % n);
    } else if (event.key === "Enter" && active >= 0) {
      event.preventDefault(); commit(active);
    }
  };

  mount(node);
  layout();
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("keydown", onKeyDown);

  const dismissal = push({ nodes: node, onDismiss: (reason) => handle.close(reason) });

  let closed = false;
  const handle = {
    node,
    isOverlay: true,
    get active() { return active; },
    get centre() { return { ...centre }; },
    highlight,
    close(reason = "manual") {
      if (closed) return;
      closed = true;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
      window.visualViewport?.removeEventListener("resize", onResize);
      dismissal.release();
      layer.release();
      unmount(node);
      if (onClose) onClose(reason);
    },
    destroy() { handle.close("destroy"); },
  };
  return handle;
}

define("wheel", "picker", ({ items = [], onPick, onClose, x, y, cancelOnCentre = true } = {}) =>
  buildWheel({
    items, onPick, onClose, cancelOnCentre,
    cls: "cx-wheel",
    hubText: "Release here to cancel",
    base: { ...FULL, startDeg: -(360 / Math.max(items.length, 1)) / 2, spanDeg: 360 },
    room: () => Math.min(window.innerWidth, window.innerHeight) / 2 - EDGE_GAP - 3,
    recentre: (radius) => ({
      x: within(x ?? Math.round(window.innerWidth / 2), radius, window.innerWidth),
      y: within(y ?? Math.round(window.innerHeight / 2), radius, window.innerHeight),
    }),
  }));

/**
 * Half a wheel, pinned to a screen edge -- the Samsung edge-panel shape.
 *
 * A control living at the edge has nowhere to open a full wheel: half of it
 * would be off-screen, and the items that landed there would be unreachable.
 * This puts the centre ON the edge and fans the items into the screen, so the
 * arc lands exactly where the thumb already is and every item is in reach.
 *
 * `at` is the position along that edge (y for left/right, x for top/bottom);
 * it defaults to the middle, and is re-derived whenever the window resizes.
 */
define("wheel", "half", ({ items = [], edge = "right", at, onPick, onClose, cancelOnCentre = true } = {}) => {
  const spec = EDGES[edge];
  if (!spec) throw new RangeError(`Unknown edge "${edge}". Known: ${Object.keys(EDGES).join(", ")}.`);

  const [ix, iy] = spec.inward;
  const base = {
    ...HALF,
    startDeg: spec.startDeg,
    spanDeg: spec.spanDeg,
    // Pushed inward by its own radius, so the whole hub is on screen instead of
    // being sliced down the middle by the edge it sits on.
    hub: { r: HALF.hub.r, x: ix * HALF.hub.r, y: iy * HALF.hub.r },
  };

  return buildWheel({
    items, onPick, onClose, cancelOnCentre,
    cls: `cx-wheel cx-wheel-half cx-wheel-${edge}`,
    hubText: "Release here to cancel",
    base,
    room: () => {
      const along = ix ? window.innerHeight : window.innerWidth, across = ix ? window.innerWidth : window.innerHeight;
      return Math.min(along / 2, across) - EDGE_GAP - 3;
    },
    recentre: (radius) => {
      const [cx, cy] = spec.anchor(window.innerWidth, window.innerHeight, at);
      return ix ? { x: cx, y: within(cy, radius, window.innerHeight) } : { x: within(cx, radius, window.innerWidth), y: cy };
    },
  });
});
