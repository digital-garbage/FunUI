// Grids of things.
//
// The adaptive one is v4's media bin generalised: it sizes off its CONTAINER,
// not the viewport, so a 280px panel lays out like a 280px panel whether the
// window is 1200px or 3000px wide.
//
// Three of these show the SAME items in different shapes -- grid, list, icons
// -- so they share one item shape and one selection behaviour. A bin that
// forgot what was selected when the view changed would be three galleries, not
// one bin in three views.

import { define, lookup } from "../internals/register.js";
import { sweep } from "../internals/sweep.js";
import { el } from "../internals/el.js";
import { glyphNode } from "../internals/icons.js";
import { applyDensity, recallCols, rememberCols, normaliseCols } from "../internals/density.js";
import { wireDragReorder } from "../internals/dragReorder.js";

const EMPTY = "Nothing here yet";

/** One item's picture: a real thumbnail, or the glyph that stands in for one. */
const STRIP_TITLES = { local: "Only on this computer", both: "On this computer and the backend", server: "Only on the backend" };

function thumbOf(item, cls = "cx-cell-thumb", marks = true) {
  const thumb = el("div", { cls });
  const glyph = () => glyphNode(item.icon || "image", "cx-cell-glyph");
  if (item.thumb) {
    // Decorative: the caption or the row's name carries it, so an alt would
    // just make a screen reader say everything twice.
    const img = el("img", { cls: "cx-cell-img", attrs: { src: item.thumb, alt: "", loading: "lazy" } });
    // A thumbnail that does not arrive falls back to the glyph rather than to
    // the browser's broken-image icon, which reads as a damaged FILE. In a bin
    // of fifty, one server hiccup would otherwise look like lost work.
    img.addEventListener("error", () => img.replaceWith(glyph()));
    thumb.append(img);
  } else {
    thumb.append(glyph());
  }
  if (marks && item.badge) thumb.append(el("span", { cls: "cx-cell-badge", text: item.badge }));
  if (marks && item.duration) thumb.append(el("span", { cls: "cx-cell-duration", text: item.duration }));
  // `strip`: "local" | "both" | "server" -- where the file is (a colored edge: yellow here only, yellow to blue on both, blue on the backend only).
  if (item.strip) thumb.append(el("span", { cls: ["cx-cell-strip", `cx-strip-${item.strip}`], attrs: { title: STRIP_TITLES[item.strip] || "", "aria-hidden": "true" } }));
  // `flags` [{text, title}]: what this item IS to the work (a reference, say): small and solid, in every view, readable at a glance.
  if ((item.flags || []).length) thumb.append(el("span", { cls: "cx-cell-flags", children: item.flags.map((f) => el("span", { cls: "cx-cell-flag", text: f.text, attrs: { title: f.title || f.text } })) }));
  return thumb;
}

/**
 * The part every view of a collection has: items, which are selected, and what
 * a click on one means. `cellFor` is the only difference between them.
 */
function collection({ items = [], empty = EMPTY, selection = [], onActivate, onContext, drag } = {},
                    host, cellFor) {
  const chosen = new Set(selection);
  let kept = new Map();               // id -> { cell, sig }: a tile is built once and kept while what it shows is unchanged

  const mark = (cell, on) => { cell.classList.toggle("cx-on", on); cell.setAttribute("aria-selected", String(on)); };

  function draw() {
    if (!items.length) {
      kept = new Map();
      host.replaceChildren(el("p", { cls: "cx-list-empty", text: empty }));
      return;
    }
    // Only a tile whose item changed is rebuilt. Rebuilding them all re-created every thumbnail and reset the
    // scroll position, and a selection change alone is just a class and an attribute.
    const next = new Map();
    const cells = items.map((item) => {
      const sig = JSON.stringify(item), old = kept.get(item.id);
      let entry = old && old.sig === sig ? old : null;
      if (!entry) {
        const cell = cellFor(item, chosen.has(item.id));
        cell.addEventListener("click", () => { if (onActivate) onActivate(item); });
        if (item.pinned) cell.classList.add("cx-cell-add");       // an action tile ("＋ add"), pinned first: not a thing, so not draggable or in the context menu
        if (onContext && !item.pinned) {
          cell.addEventListener("contextmenu", (e) => { e.preventDefault(); onContext(item, e); });
        }
        if (drag && !item.pinned) {       // { type, data(item) }: a tile that can be dropped elsewhere
          cell.draggable = true;
          cell.addEventListener("dragstart", (e) => { e.dataTransfer.setData(drag.type, JSON.stringify(drag.data(item))); e.dataTransfer.effectAllowed = "copy"; });
        }
        entry = { cell, sig };
      }
      mark(entry.cell, chosen.has(item.id));
      next.set(item.id, entry);
      return entry.cell;
    });
    kept = next;
    const now = [...host.children];
    // a rebuilt tile swaps in place when every other tile stays where it is, so a tile with the keyboard focus keeps it
    if (now.length === cells.length && cells.every((cell, i) => cell === now[i] || !cell.parentNode)) cells.forEach((cell, i) => { if (cell === now[i]) return; const had = now[i] === document.activeElement; now[i].replaceWith(cell); if (had) cell.focus({ preventScroll: true }); });
    else if (now.length !== cells.length || cells.some((cell, i) => cell !== now[i])) host.replaceChildren(...cells);
  }
  draw();

  return {
    draw,
    get value() { return [...chosen]; },
    setValue(next) { chosen.clear(); for (const v of next || []) chosen.add(v); draw(); },
    setItems(next) { items = next || []; draw(); },
    cells: () => items.filter((item) => !item.pinned && kept.has(item.id)).map((item) => [item.id, kept.get(item.id).cell]),
  };
}

/** Many tiles picked by pulling a rectangle over them: `setSweep({ onStart, onSweep(ids) })` turns it on, `setSweep(null)` off. Tiles cannot be dragged elsewhere meanwhile. */
function sweeping(node, api) {
  let off = null;
  return (how) => {
    if (Boolean(how) === Boolean(off)) return;
    if (off) { off(); off = null; } else off = sweep(node, { cells: api.cells, ...how });
  };
}

const option = (on, extra = {}) => ({ type: "button", role: "option", "aria-selected": String(on), ...extra });

define("gallery", "adaptive", (props = {}) => {
  const { id = "gallery", cols } = props;
  const grid = el("div", { cls: "cx-gallery", attrs: { role: "listbox", "aria-multiselectable": "true" } });
  applyDensity(grid, cols === undefined ? recallCols(id) : cols);

  const api = collection(props, grid, (item, on) => {
    const cell = el("button", { cls: ["cx-cell", on ? "cx-on" : null, "cx-focusable"], attrs: option(on) });
    cell.append(thumbOf(item), el("span", { cls: "cx-cell-name", text: item.label }));
    return cell;
  });

  const node = el("div", { cls: "cx-gallery-wrap", children: grid });
  return {
    node,
    get value() { return api.value; },
    setValue: api.setValue,
    setItems: api.setItems,
    setSweep: sweeping(node, api),
    setCols(next) {
      const n = normaliseCols(next);
      applyDensity(grid, n);
      rememberCols(id, n);
    },
    destroy: () => node.remove(),
  };
});

/**
 * The same items as tiles with no captions: as many as fit, the name on hover
 * and to a screen reader. For a bin holding dozens of results, where what is
 * being read is the picture and not its filename.
 */
define("gallery", "icons", (props = {}) => {
  const grid = el("div", { cls: ["cx-gallery", "cx-gallery-icons"],
    attrs: { role: "listbox", "aria-multiselectable": "true" } });

  const api = collection(props, grid, (item, on) => {
    // title AND aria-label: without a caption the tile has no accessible name
    // at all, and a title alone is not one on a control.
    const cell = el("button", { cls: ["cx-cell", "cx-cell-icon", on ? "cx-on" : null, "cx-focusable"],
      attrs: option(on, { title: item.label, "aria-label": item.label }) });
    // No badge or duration: 9px of text over a 48px tile covers the picture the
    // tile exists to show, and this view is chosen to see many pictures at once.
    cell.append(thumbOf(item, "cx-cell-thumb", false));
    return cell;
  });

  const node = el("div", { cls: "cx-gallery-wrap", children: grid });
  return {
    node,
    get value() { return api.value; },
    setValue: api.setValue,
    setItems: api.setItems,
    setSweep: sweeping(node, api),
    destroy: () => node.remove(),
  };
});

/** The same items as rows: a small picture, the whole name, and what it is. */
define("gallery", "list", (props = {}) => {
  const body = el("div", { cls: "cx-media-list", attrs: { role: "listbox" } });

  const api = collection(props, body, (item, on) => el("button", {
    cls: ["cx-media-row", on ? "cx-on" : null, "cx-focusable"],
    attrs: option(on),
    children: [
      // No badge or duration over a 40px picture -- they would cover it. The
      // row has room to say both in words instead.
      thumbOf(item, "cx-media-row-thumb", false),
      el("span", { cls: "cx-media-row-name", text: item.label }),
      item.hint ? el("span", { cls: "cx-media-row-hint", text: item.hint }) : null,
    ].filter(Boolean),
  }));

  const node = el("div", { cls: "cx-gallery-wrap", children: body });
  return {
    node,
    get value() { return api.value; },
    setValue: api.setValue,
    setItems: api.setItems,
    setSweep: sweeping(node, api),
    destroy: () => node.remove(),
  };
});

/** Rows of a name and what it is, nothing to look at: a list of projects. `short`: a long list scrolls inside a part of the window's height. */
define("gallery", "rows", (props = {}) => {
  const body = el("div", { cls: ["cx-pick-rows", props.short ? "cx-pick-rows-short" : null], attrs: { role: "listbox" } });
  const api = collection(props, body, (item, on) => el("button", {
    cls: ["cx-pick-row", on ? "cx-on" : null, "cx-focusable"],
    attrs: { ...option(on), ...(item.title ? { title: item.title } : {}) },
    children: [el("span", { cls: "cx-pick-name", text: item.label }),
      item.hint ? el("span", { cls: "cx-pick-hint", text: item.hint }) : null].filter(Boolean),
  }));
  return { node: body, get value() { return api.value; }, setValue: api.setValue, setItems: api.setItems,
    /** Scrolls the list alone until the chosen row is in sight. */
    showValue() { const on = body.querySelector(".cx-on"); if (on) body.scrollTop = Math.min(on.offsetTop - body.offsetTop, Math.max(body.scrollTop, on.offsetTop - body.offsetTop + on.offsetHeight - body.clientHeight)); },
    destroy: () => body.remove() };
});

/** Large clickable cards: the wizard's "what are you making?" choices. */
define("gallery", "cards", ({ items = [], value, onActivate } = {}) => {
  let current = value;
  const node = el("div", { cls: "cx-cards", attrs: { role: "radiogroup" } });
  const cards = items.map((item) => {
    const card = el("button", {
      cls: ["cx-card", "cx-focusable"],
      attrs: { type: "button", role: "radio", "aria-checked": String(item.id === current) },
      children: [
        item.icon ? el("span", { cls: "cx-card-icon", text: item.icon, attrs: { "aria-hidden": "true" } }) : null,
        el("span", { cls: "cx-card-title", text: item.label }),
        item.hint ? el("span", { cls: "cx-hint", text: item.hint }) : null,
      ].filter(Boolean),
    });
    card.classList.toggle("cx-on", item.id === current);
    card.addEventListener("click", () => {
      current = item.id;
      for (const { item: i, card: c } of cards) {
        c.classList.toggle("cx-on", i.id === current);
        c.setAttribute("aria-checked", String(i.id === current));
      }
      if (onActivate) onActivate(item);
    });
    node.append(card);
    return { item, card };
  });
  return { node, get value() { return current; }, destroy: () => node.remove() };
});

/**
 * A single scrolling row: filmstrips, segment strips, recent items.
 *
 * Selectable like its siblings, and through the same `collection` -- a strip is
 * the one shape whose whole job is "which of these am I on", and one that could
 * only be clicked THROUGH left the caller drawing its own current-item marker
 * over a row that did not have the concept.
 */
define("gallery", "strip", ({ onReorder, ...props } = {}) => {
  const node = el("div", { cls: "cx-strip", attrs: { role: "listbox", "aria-label": props.label } });

  const api = collection(props, node, (item, on) => {
    const cell = el("button", {
      cls: ["cx-strip-cell", on ? "cx-on" : null, item.rating ? "cx-rated" : null,
            item.excluded ? "cx-excluded" : null, "cx-focusable"],
      attrs: option(on, { title: item.label, "aria-label": item.label,
                          "data-rating": item.rating || undefined,
                          // The item's OWN id, not just its position -- a
                          // reorder tracked by index goes stale the moment
                          // anything redraws the strip mid-drag (a scene
                          // removed by keyboard while the mouse is still
                          // held down, for one), since a redraw can happen on
                          // its own input channel independent of the drag.
                          "data-id": item.id,
                          // Draggable whether or not `onReorder` is given: a
                          // drag with nowhere to report to is inert, not wired
                          // -- the delegated listeners below are the only thing
                          // that acts on it, and they no-op without a handler.
                          draggable: "true" }) });
    // As wide as what it stands for is long, which is what turns a row of equal
    // boxes into something that reads as time. Bounded at both ends: one very
    // long clip beside short ones must not squeeze the rest to a sliver.
    if (item.weight) cell.style.flexGrow = String(Math.min(6, Math.max(1, Number(item.weight) || 1)));
    // The same fallback the grid has: a thumbnail that does not arrive shows the
    // glyph, not the browser's broken-image icon, which reads as a damaged file.
    cell.append(thumbOf(item, "cx-strip-face", false));
    if (item.badge) cell.append(el("span", { cls: "cx-cell-badge", text: item.badge }));
    return cell;
  });

  wireDragReorder(node, ".cx-strip-cell", onReorder);

  return {
    node,
    get value() { return api.value; },
    setValue: api.setValue,
    setItems: api.setItems,
    destroy: () => node.remove(),
  };
});

/**
 * A scale over something laid out in a row: where each part begins.
 *
 * The marks are given rather than computed from an interval -- what a person
 * looks for on a timeline is where one scene becomes the next, and at 24 frames
 * a second a tick per second is a picket fence.
 */
define("ruler", "default", ({ marks = [], total = 1, label } = {}) => {
  const node = el("div", { cls: "cx-ruler", attrs: { role: "presentation", "aria-label": label } });

  function set(next = [], span = 1) {
    node.replaceChildren();
    for (const mark of next) {
      const tick = el("span", { cls: "cx-ruler-mark", text: mark.label, attrs: { title: mark.hint } });
      // Percent, so the ruler tracks the row above it at any width.
      tick.style.insetInlineStart = `${Math.min(100, Math.max(0, (mark.at || 0) * 100))}%`;
      node.append(tick);
    }
    node.dataset.total = String(span);
  }

  set(marks, total);
  return { node, set, destroy: () => node.remove() };
});

/** Which cell of a cols x rows grid over the picture itself (not the bars beside it) a point falls in, or null. */
export function cellAt(video, x, y, cols = 4, rows = 4) {
  const rect = video.getBoundingClientRect();
  const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
  const axis = (v, box, size, n) => Math.floor(n * ((v - box / 2) / (size * scale) + .5));
  const col = axis(x - rect.left, rect.width, video.videoWidth, cols);
  const row = axis(y - rect.top, rect.height, video.videoHeight, rows);
  return col >= 0 && col < cols && row >= 0 && row < rows ? row * cols + col : null;
}

/**
 * The result, big. One image or one video, or an empty state before there is
 * either -- because "nothing has been generated" and "the picture failed to
 * load" have to look different, and a bare <img> with a broken src looks like
 * neither.
 */
define("viewer", "media", ({ src, kind = "image", empty = "Nothing yet", onError, controls = true, loop = true, short = false } = {}) => {
  const stage = el("div", { cls: "cx-viewer-stage" });
  let current = null;
  let currentKind = kind;
  let currentFile = null;
  let mediaEl = null;
  let look = null;

  // How the picture is drawn (zoom, flip, blur, fade, fit): numbers and keywords from a feature, turned into style here.
  function paintLook() {
    if (!mediaEl) return;
    const l = look || {};
    mediaEl.style.transform = l.transform || "";
    mediaEl.style.filter = l.filter || "";
    mediaEl.style.objectFit = l.fit || "";
    mediaEl.style.opacity = l.opacity == null ? "" : String(l.opacity);
    // `box`: the picture as it lies in a frame of another shape. Sizes follow the stage by themselves (container units), so a resize needs no redraw.
    const b = l.box, part = (x) => `${(x * 100).toFixed(3)}%`;
    stage.classList.toggle("cx-viewer-framed", Boolean(b));
    mediaEl.style.inlineSize = b ? `calc(min(100cqw, 100cqh * ${b.frame.toFixed(5)}) * ${b.wide.toFixed(5)})` : "";
    mediaEl.style.aspectRatio = b ? b.picture.toFixed(5) : "";
    mediaEl.style.clipPath = b && (b.cut[0] > 0.0005 || b.cut[1] > 0.0005) ? `inset(${part(b.cut[1])} ${part(b.cut[0])})` : "";
  }

  // `preload: auto`: Firefox otherwise reads only the start of the file until Play, then drops frames in the first seconds while it catches up.
  function show(next, nextKind = kind, file = null) {
    current = next || null;
    currentKind = nextKind;
    currentFile = current ? file : null;
    if (mediaEl && mediaEl.tagName === "VIDEO") { mediaEl.removeAttribute("src"); mediaEl.load(); }       // a video left behind must give its connection back
    mediaEl = null;
    stage.replaceChildren();
    if (!current) {
      stage.append(el("p", { cls: "cx-list-empty", text: empty }));
      return;
    }
    const media = nextKind === "video"
      ? el("video", { cls: "cx-viewer-media", attrs: { src: current, preload: "auto", controls: controls ? "" : undefined, loop: loop ? "" : undefined, playsinline: "" } })
      : el("img", { cls: "cx-viewer-media", attrs: { src: current, alt: "" } });
    mediaEl = media;
    // A failed load is reported rather than left as a broken icon: the file is
    // produced by a run, so it not arriving is a fault worth naming.
    media.addEventListener("error", () => {
      stage.replaceChildren(el("p", { cls: "cx-list-empty", text: "This result could not be loaded." }));
      mediaEl = null;
      // Nothing is actually showing any more -- `file` saying otherwise is
      // what let "Save to bin" silently bin a dead reference from this exact
      // state, the one place the panel itself says there is nothing here.
      currentFile = null;
      if (onError) onError(current);
    });
    stage.append(media);
    paintLook();
  }

  show(src, kind);
  const node = el("div", { cls: ["cx-viewer", short && "cx-viewer-short"], children: stage });
  let endGrid = () => {};

  // The hit surface lies above the video and covers only the picture, not the bars beside it.
  function pickCells({ cols = 4, rows = 4, value = null, onPick } = {}) {
    endGrid();
    const video = mediaEl;
    let cell = value;
    const marker = el("div", { cls: "cx-viewer-cell" });
    const surface = el("div", { cls: "cx-viewer-grid", children: marker });
    marker.style.width = 100 / cols + "%";
    marker.style.height = 100 / rows + "%";
    const paint = () => {
      if (!video.videoWidth || !video.videoHeight) return;
      const rect = video.getBoundingClientRect(), parent = node.getBoundingClientRect();
      const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
      const w = video.videoWidth * scale, h = video.videoHeight * scale;
      Object.assign(surface.style, { display: "block", width: w + "px", height: h + "px",
        left: rect.left - parent.left + (rect.width - w) / 2 + "px",
        top: rect.top - parent.top + (rect.height - h) / 2 + "px" });
      marker.style.display = cell == null ? "none" : "block";
      if (cell != null) {
        marker.style.left = (cell % cols) * (100 / cols) + "%";
        marker.style.top = Math.floor(cell / cols) * (100 / rows) + "%";
      }
    };
    const resize = typeof ResizeObserver === "function" ? new ResizeObserver(paint) : null;
    resize?.observe(video);
    video.addEventListener("loadedmetadata", paint);
    surface.addEventListener("click", (event) => {
      const hit = cellAt(video, event.clientX, event.clientY, cols, rows);
      if (hit === null) return;
      cell = hit;
      paint();
      onPick?.(hit);
    });
    node.append(surface);
    paint();
    endGrid = () => { resize?.disconnect(); video.removeEventListener("loadedmetadata", paint); surface.remove(); endGrid = () => {}; };
    return endGrid;
  }
  return {
    node,
    get value() { return current; },
    get kind() { return currentKind; },
    // The file this came from -- {filename, subfolder, type} -- when the
    // caller had one to give. Null for anything shown by URL alone, which is
    // not enough to name a file back to the server with.
    get file() { return currentFile; },
    /** The <video>/<img> element on screen, or null. */
    get element() { return mediaEl; },
    /** { transform, filter, fit: "contain" | "cover", opacity, box: { frame, picture, wide, cut } } -> how the picture is drawn now; null clears it. Kept across sources. */
    setLook(next) { look = next || null; paintLook(); },
    setValue: (next) => show(next, kind),
    setSource: (next, nextKind, file) => show(next, nextKind || kind, file),
    /**
     * The video frame (or the picture) on screen right now, as a PNG blob -- null if nothing is
     * shown or there is nothing yet to draw (a video that has not loaded
     * its first frame has no dimensions to capture at).
     */
    captureFrame() {
      const w = mediaEl && (mediaEl.videoWidth || mediaEl.naturalWidth), h = mediaEl && (mediaEl.videoHeight || mediaEl.naturalHeight);
      if (!w) return Promise.resolve(null);
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      canvas.getContext("2d").drawImage(mediaEl, 0, 0);
      return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    },
    /** Lets a click mark one cell of a grid over the video: `onPick(cell)`, counted by rows. Returns what takes it away again. */
    pickCells,
    destroy: () => { endGrid(); show(null); node.remove(); },
  };
});

/**
 * A layer over its parent that shows one file (a picture, a clip with controls, a sound with controls) and a close button.
 * `show({ src, kind })` opens it, `close()` shuts it and gives the connection back. The parent is whatever it is appended to.
 */
define("viewer", "cover", ({ onClose, onError, label = "Close preview" } = {}) => {
  const layer = el("div", { cls: "cx-viewer-cover" });
  layer.hidden = true;
  let media = null;
  const release = () => {
    if (media && media.tagName !== "IMG") { media.removeAttribute("src"); media.load(); }       // give the connection back
    media = null;
    layer.replaceChildren(x.node);
  };
  const close = () => {
    const was = !layer.hidden;
    release(); layer.hidden = true;
    if (was && onClose) onClose();
  };
  const x = lookup("iconButton", "sm")({ icon: "close", label, onClick: close });
  layer.append(x.node);
  return {
    node: layer,
    get isOpen() { return !layer.hidden; },
    show({ src, kind = "image" } = {}) {
      release();
      if (!src) { layer.hidden = true; return; }
      const tag = kind === "image" ? "img" : kind === "audio" ? "audio" : "video";
      media = el(tag, { cls: ["cx-viewer-cover-media", `cx-viewer-cover-${tag}`], attrs: { src, controls: tag === "img" ? undefined : "", autoplay: tag === "img" ? undefined : "", alt: tag === "img" ? "" : undefined } });
      const mine = media, failed = () => { if (onError && media === mine) onError(kind); };
      media.addEventListener("error", failed);
      if (tag === "video") media.addEventListener("loadedmetadata", () => { if (!mine.videoWidth) failed(); });          // its sound plays, its pictures cannot
      layer.replaceChildren(media, x.node);
      layer.hidden = false;
    },
    close,
    destroy: () => { release(); layer.remove(); },
  };
});
