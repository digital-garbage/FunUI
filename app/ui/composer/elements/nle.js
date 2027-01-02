// The cutting-room timeline: a ruler in seconds over lanes of clips, a sticky gutter naming each lane, and a
// playhead through all of it. Draws and reports -- what a clip IS, and what a drag MEANS, belong to the feature.
//
//   lanes: [{ id, label, kind: "video" | "scene" | "audio" | "overlay", move?, slip?, note?, insertAt?, clips: [clip] }]
//          `note`: what the "?" beside the lane's name says; `insertAt(ids, sec, reach)`: the divider near `sec` where the dragged clips would go in between, or null
//   clip:  { id, start, dur, title?, head?: [text], badge?, body?, thumbs?: [url],
//            actions?: [{ label, title, onClick, disabled? }], selected?, focus?, excluded?, rating?, trim?, room?: [sec, sec], wave?: [0..1] }
//          `room`: how far its start and its end can be pulled out
//   callbacks: onSeek(sec) onSelect(id, { additive, range }) onTrim(id, "in"|"out", deltaSec) onMove(id, deltaSec, ids) onInsert(id, atSec, ids)
//              onContext(id, event): a right-click on a clip, or the menu key while it has the focus
//              `ids`: every clip that was dragged along

import { define } from "../internals/register.js";
import { el } from "../internals/el.js";
import { drag } from "../internals/drag.js";
import { hintButton } from "../internals/hintmark.js";
import { snapDelta } from "../internals/snap.js";

const NICE = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
const MIN_TICK_PX = 64;
const MIN_CLIP_PX = 12;
const READABLE_PX = 36;      // narrower than this a clip shows no words or signs, only cut-off slivers of them: they go into its hint
const TAIL_SECONDS = 2;          // room past the last clip to drop or seek into
const EDGE_PX = 48;          // this close to the side of the window a dragged clip scrolls the timeline
const SCROLL_PX = 24;        // and this far at most each frame
const MOVE_THRESHOLD_PX = 12;    // a press that travels less than this is a click, not a move

/** The outline of a sound, mirrored about its middle, stretched over whatever width the clip has. */
let waveNo = 0;          // each outline names its own shading
function waveNode(values) {
  const svg = "http://www.w3.org/2000/svg", node = document.createElementNS(svg, "svg"), path = document.createElementNS(svg, "path");
  const tall = values.map((v) => Math.max(0.04, Math.sqrt(Math.max(0, Math.min(1, v)))).toFixed(3));     // quiet sound stays readable
  const edge = (sign) => tall.map((v, i) => `${i} ${(1 - sign * v).toFixed(3)}L${i + 1} ${(1 - sign * v).toFixed(3)}`);
  path.setAttribute("d", `M${edge(1).join("L")}L${edge(-1).map((s) => s.split("L").reverse().join("L")).reverse().join("L")}Z`);
  node.setAttribute("class", "cx-nle-wave");
  node.setAttribute("viewBox", `0 0 ${tall.length} 2`);
  node.setAttribute("preserveAspectRatio", "none");
  node.setAttribute("aria-hidden", "true");
  // shaded from both edges to the middle: the loud heart of the sound is the brightest
  const shade = document.createElementNS(svg, "linearGradient");
  shade.setAttribute("id", `cx-wave-${waveNo += 1}`);
  shade.setAttribute("x1", "0"); shade.setAttribute("x2", "0"); shade.setAttribute("y1", "0"); shade.setAttribute("y2", "1");
  for (const [at, tone] of [[0, "edge"], [0.5, "core"], [1, "edge"]]) {
    const stop = document.createElementNS(svg, "stop");
    stop.setAttribute("offset", String(at));
    stop.setAttribute("class", `cx-nle-wave-${tone}`);
    shade.append(stop);
  }
  path.setAttribute("fill", `url(#${shade.getAttribute("id")})`);
  node.append(shade, path);
  return node;
}

const tickEvery = (px) => NICE.find((s) => s * px >= MIN_TICK_PX) || NICE[NICE.length - 1];
const clock = (s) => {
  const whole = Math.max(0, Math.floor(s));
  return `${String(Math.floor(whole / 60)).padStart(2, "0")}:${String(whole % 60).padStart(2, "0")}${s % 1 >= 0.5 ? ".5" : ""}`;
};

define("timeline", "stage", ({ pxPerSecond = 80, label = "Timeline", lanes: initial = [], onSeek, onSelect, onTrim, onMove, onInsert, onActivate, onClear, onContext } = {}) => {
  let px = pxPerSecond;
  let lanes = initial;
  let playhead = 0;
  let disposers = [];
  let shown = "";                          // the lanes as last handed in, to tell a change from a repeat
  let pressed = false, waits = false;      // a clip is being dragged, or its button pressed: what arrives meanwhile is drawn after it, or the press would end on nothing

  const gutter = el("div", { cls: "cx-nle-gutter" });
  const ruler = el("div", { cls: "cx-nle-ruler" });
  const laneBox = el("div", { cls: "cx-nle-lanes" });
  const grip = el("div", { cls: "cx-nle-playhead-grip", attrs: { "aria-label": "Drag playhead to scrub", title: "Drag to scrub" } });
  const head = el("div", { cls: "cx-nle-playhead", children: [grip] });
  const marks = new Map();       // the "?" of each lane with a note: kept over redraws, so an open note stays open
  const markOf = (lane) => {
    const had = marks.get(lane.id);
    if (had && had.note === lane.note) return had.node;
    if (had) had.close();
    const made = { ...hintButton(lane.label, () => lane.note), note: lane.note };
    marks.set(lane.id, made);
    return made.node;
  };
  const seamMark = el("div", { cls: "cx-nle-insert", attrs: { "aria-hidden": "true" } });
  seamMark.hidden = true;
  const content = el("div", { cls: "cx-nle-content", children: [ruler, laneBox, seamMark, head] });
  const stage = el("div", { cls: "cx-nle-stage", children: [gutter, content] });
  // The timeline's own scroll bar: a system that hides its bars until something scrolls (a Mac) leaves Firefox nothing to take hold of.
  const thumb = el("div", { cls: "cx-nle-thumbar" });
  const bar = el("div", { cls: "cx-nle-bar", attrs: { "aria-hidden": "true" }, children: [thumb] });
  bar.hidden = true;
  const node = el("div", { cls: "cx-nle", attrs: { role: "application", "aria-label": label }, children: [stage, bar] });
  function drawBar() {
    const whole = node.scrollWidth, seen = node.clientWidth;
    bar.hidden = !(seen > 0 && whole > seen + 1);
    if (bar.hidden) return;
    const track = bar.clientWidth, size = Math.max(32, (seen / whole) * track);
    thumb.style.width = `${size}px`;
    thumb.style.transform = `translateX(${(node.scrollLeft / (whole - seen)) * (track - size)}px)`;
  }
  /** The thumb's travel for `dx` pixels, as a distance along the cut. */
  const along = (dx) => dx * (node.scrollWidth - node.clientWidth) / Math.max(1, bar.clientWidth - thumb.offsetWidth);
  let held = 0;
  const stopBar = drag(bar, {
    onStart: ({ event }) => {
      if (event.target !== thumb) {          // a press beside the thumb brings it there
        const box = thumb.getBoundingClientRect();
        node.scrollLeft += along(event.clientX - (box.left + box.width / 2));
      }
      held = node.scrollLeft;
    },
    onMove: ({ dx }) => { node.scrollLeft = held + along(dx); },
  });
  node.addEventListener("scroll", drawBar);

  const spanOf = () => Math.max(1, ...lanes.flatMap((l) => l.clips.map((c) => c.start + c.dur))) + TAIL_SECONDS;
  const timeAt = (clientX) => Math.max(0, (clientX - content.getBoundingClientRect().left) / px);

  function drawRuler(span) {
    ruler.replaceChildren();
    const every = tickEvery(px);
    for (let s = 0; s <= span; s += every) {
      const tick = el("span", { cls: "cx-nle-tick", text: clock(s) });
      tick.style.insetInlineStart = `${s * px}px`;
      ruler.append(tick);
    }
  }

  // Every other clip's edges, the playhead and zero: what a dragged edge sticks to (Shift holds it free).
  const SNAP_PX = 10;
  const anchorsFor = (ids) => [0, playhead, ...lanes.flatMap((l) => l.clips.filter((c) => !ids.includes(c.id)).flatMap((c) => [c.start, c.start + c.dur]))];
  const snapped = (ids, edges, dxSec, event) => (event && event.shiftKey ? dxSec : snapDelta(dxSec, edges, anchorsFor(ids), SNAP_PX / px));

  /** The line where a dragged clip would go in between two others; null takes it away. */
  function markInsert(sec, laneId) {
    seamMark.hidden = sec === null || sec === undefined;
    if (seamMark.hidden) return;
    const row = [...laneBox.children].find((n) => n.dataset.lane === laneId);
    if (!row) { seamMark.hidden = true; return; }
    seamMark.style.insetInlineStart = `${sec * px}px`;
    seamMark.style.insetBlockStart = `${row.offsetTop}px`;
    seamMark.style.blockSize = `${row.offsetHeight}px`;
  }

  // A clip's drag as the timeline sees it: what is scrolled meanwhile counts as distance, and holding the clip at a side scrolls on.
  function dragOver(handle, { onStart, onMove, onEnd, holds = true }) {
    let from = 0, last = null, frame = 0;
    const real = (e) => ({ ...e, dx: e.dx + node.scrollLeft - from });
    const scrolled = () => { if (last) onMove(real(last)); };
    const step = () => {
      frame = 0;
      if (!last) return;
      const box = node.getBoundingClientRect(), left = box.left + gutter.offsetWidth;
      const pull = last.x > box.right - EDGE_PX ? (last.x - box.right) / EDGE_PX + 1 : last.x < left + EDGE_PX ? (last.x - left) / EDGE_PX - 1 : 0;
      if (box.width && pull && Math.abs(last.dx) >= MOVE_THRESHOLD_PX) node.scrollLeft += Math.max(-1, Math.min(1, pull)) * SCROLL_PX;       // its scroll event moves the clip along
      frame = window.requestAnimationFrame(step);
    };
    const over = () => { last = null; window.cancelAnimationFrame(frame); node.removeEventListener("scroll", scrolled); };
    const stop = drag(handle, {
      onStart: (e) => { from = node.scrollLeft; last = null; node.addEventListener("scroll", scrolled); onStart(e); },
      onMove: (e) => { last = e; handle.closest(".cx-nle-clip").classList.toggle("cx-held", holds && Math.abs(real(e).dx) >= MOVE_THRESHOLD_PX); if (!frame) frame = window.requestAnimationFrame(step); onMove(real(e)); },
      onEnd: (e) => { over(); frame = 0; handle.closest(".cx-nle-clip")?.classList.remove("cx-held"); onEnd(real(e)); },
    });
    return () => { over(); stop(); };
  }

  function clipNode(lane, clip) {
    const parts = [];
    if (clip.head || clip.actions) {
      parts.push(el("div", { cls: "cx-nle-clip-head", children: [
        ...(clip.head || []).map((t) => el("span", { cls: "cx-nle-clip-tag", text: t.text || t, attrs: { title: t.title } })),       // a tag is words, or a sign with a hint: { text, title }
        el("span", { cls: "cx-nle-clip-actions", children: (clip.actions || []).map((a) => el("button", {
          cls: ["cx-nle-clip-action", "cx-focusable"], text: a.label,
          attrs: { type: "button", title: a.title, "data-action": "", disabled: Boolean(a.disabled) },
          on: { click: (e) => { e.stopPropagation(); a.onClick(); } },
        })) }),
      ] }));
    }
    const words = [clip.title ? el("div", { cls: "cx-nle-clip-title", text: clip.title }) : null,
      clip.body ? el("div", { cls: "cx-nle-clip-body", text: clip.body }) : null].filter(Boolean);
    if (clip.thumbs && clip.thumbs.length) {
      const strip = el("div", { cls: "cx-nle-strip", children: clip.thumbs.map((url) => el("img", { cls: "cx-nle-thumb", attrs: { src: url, alt: "", loading: "lazy" } })) });
      // The words sit after the picture, not under it: below, a short clip leaves them no room to read.
      parts.push(words.length ? el("div", { cls: "cx-nle-clip-row", children: [strip, el("div", { cls: "cx-nle-clip-words", children: words })] }) : strip);
    } else parts.push(...words);
    if (clip.wave && clip.wave.length) parts.push(waveNode(clip.wave));
    if (clip.trim) {
      for (const edge of ["in", "out"]) parts.push(el("span", { cls: ["cx-nle-trim", `cx-nle-trim-${edge}`], attrs: { "data-trim": edge } }));
    }
    const cell = el("div", {
      cls: ["cx-nle-clip", `cx-nle-clip-${lane.kind}`, clip.selected ? "cx-on" : null, clip.focus ? "cx-focus" : null,
        clip.excluded ? "cx-excluded" : null, clip.rating ? "cx-rated" : null],
      attrs: { role: "option", tabindex: "0", "aria-selected": String(Boolean(clip.selected)), "aria-label": clip.title || clip.id,
        "data-id": clip.id, "data-rating": clip.rating || undefined },
      children: parts,
    });
    cell.style.insetInlineStart = `${clip.start * px}px`;
    cell.style.width = `${Math.max(MIN_CLIP_PX, clip.dur * px)}px`;
    if (clip.dur * px < READABLE_PX) { cell.classList.add("cx-narrow"); cell.title = clip.title || clip.body || ""; }
    cell.addEventListener("dblclick", (e) => { if (!e.target.closest("[data-action]")) onActivate?.(clip.id); });
    if (onContext) cell.addEventListener("contextmenu", (e) => { e.preventDefault(); onContext(clip.id, e); });
    cell.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect && onSelect(clip.id, {}); } });

    let slipping = false;
    /** How far an edge was pulled, in seconds: onto a neighbour's edge when close, and no farther than there is room for. */
    const pulled = (edge, dx, event) => {
      const d = snapped([clip.id], [edge === "out" ? clip.start + clip.dur : clip.start], dx / px, event), [left, right] = clip.room || [Infinity, Infinity];
      return edge === "out" ? Math.min(d, right) : Math.max(d, -left);
    };
    // Trim handles first, then the body: a press on a handle must not also move the clip.
    cell.querySelectorAll("[data-trim]").forEach((h) => disposers.push(dragOver(h, {
      onStart: ({ event }) => { event.stopPropagation(); slipping = Boolean(lane.slip && event.altKey && h.dataset.trim === "in"); },       // Alt on the left edge slides what plays, not the length
      onMove: ({ dx, event }) => {
        if (slipping) { cell.title = `slip ${dx >= 0 ? "+" : ""}${(dx / px).toFixed(2)}s`; return; }
        const edge = h.dataset.trim;
        dx = pulled(edge, dx, event) * px;
        const dur = Math.max(0.1, clip.dur + (edge === "out" ? dx : -dx) / px);
        cell.style.width = `${Math.max(MIN_CLIP_PX, dur * px)}px`;
        if (edge === "in") cell.style.insetInlineStart = `${(clip.start + (clip.dur - dur)) * px}px`;
      },
      onEnd: ({ dx, cancelled, event }) => {
        if (slipping) { cell.title = clip.title || ""; if (!cancelled && onTrim && dx) onTrim(clip.id, "slip", dx / px); slipping = false; draw(); return; }
        dx = pulled(h.dataset.trim, dx, event) * px;
        if (!cancelled && onTrim && dx) onTrim(clip.id, h.dataset.trim, dx / px);
        draw();
      },
    })));

    let moved = false, along = [], seam = null;
    // Picked clips travel together; a drag of one that is not picked takes only it.
    const group = () => (clip.selected ? lane.clips.filter((c) => c.selected).map((c) => c.id) : [clip.id]);
    const shift = (x) => along.forEach((n) => { n.style.transform = x; });
    /** How far the clips go, in seconds: an edge sticks to a neighbour's, and none starts before zero. */
    const slid = (ids, dx, event) => Math.max(snapped(ids, [clip.start, clip.start + clip.dur], dx / px, event), -Math.min(...lane.clips.filter((c) => ids.includes(c.id)).map((c) => c.start)));
    disposers.push(dragOver(cell, {
      holds: Boolean(lane.move),
      onStart: ({ event }) => { seam = null; if (event.target.closest("[data-action],[data-trim]")) { moved = null; return; } moved = false; },
      onMove: ({ dx, x, event }) => {
        if (moved === null || !lane.move) return;
        if (Math.abs(dx) >= MOVE_THRESHOLD_PX) moved = true;
        if (!moved) return;
        const ids = group();
        along = [...cell.parentNode.children].filter((n) => ids.includes(n.dataset.id));
        shift(`translateX(${slid(ids, dx, event) * px}px)`);
        seam = lane.insertAt ? lane.insertAt(ids, timeAt(x), SNAP_PX / px) : null;
        markInsert(seam, lane.id);
      },
      onEnd: ({ dx, event, cancelled }) => {
        shift(""); markInsert(null);
        if (moved === null || cancelled) return;
        if (!moved) {
          if (onSelect) onSelect(clip.id, { additive: event.metaKey || event.ctrlKey, range: event.shiftKey });
          return;
        }
        const ids = group();
        if (seam !== null && onInsert) onInsert(clip.id, seam, ids);
        else if (onMove) onMove(clip.id, slid(ids, dx, event), ids);          // the clip goes where it was dropped, in seconds
        draw();
      },
    }));
    return cell;
  }

  const redraw = () => { if (pressed) waits = true; else draw(); };
  function draw() {
    waits = false;
    disposers.forEach((d) => d());
    disposers = [];
    const span = Math.max(spanOf(), ((node.clientWidth || 0) - 96) / px);       // the ruler runs to the window's edge, as an editor's does
    content.style.width = `${span * px}px`;
    drawRuler(span);
    gutter.replaceChildren(el("div", { cls: "cx-nle-gutter-ruler" }));
    laneBox.replaceChildren();
    for (const lane of lanes) {
      gutter.append(el("div", { cls: ["cx-nle-gutter-lane", `cx-nle-lane-${lane.kind}`], children: [el("span", { text: lane.label }), lane.note && markOf(lane)].filter(Boolean) }));
      const row = el("div", { cls: ["cx-nle-lane", `cx-nle-lane-${lane.kind}`], attrs: { role: "listbox", "aria-label": lane.label, "data-lane": lane.id }, children: lane.clips.map((c) => clipNode(lane, c)) });
      laneBox.append(row);
    }
    head.style.transform = `translateX(${Math.max(0, playhead) * px}px)`;
    drawBar();
  }

  // Drag the ruler or the head to scrub. Clip gestures remain independent.
  const seek = ({ x }) => { if (onSeek) onSeek(Math.min(spanOf(), timeAt(x))); };
  const scrub = (handle) => drag(handle, { onStart: (e) => { node.classList.add("cx-nle-scrubbing"); seek(e); }, onMove: seek,
    onEnd: () => node.classList.remove("cx-nle-scrubbing") });
  laneBox.addEventListener("pointerdown", (e) => { if (e.button === 0 && e.target.closest(".cx-nle-clip")) pressed = e.target.closest("[data-action]") ? "button" : "clip"; }, true);          // before the handle, which keeps the press to itself
  const release = () => {
    if (!pressed) return;
    if (pressed === "clip") pressed = false;                  // its own answer to the release draws at once
    setTimeout(() => { pressed = false; if (waits) draw(); });        // a button's click comes after the release
  };
  window.addEventListener("pointerup", release, true); window.addEventListener("pointercancel", release, true); window.addEventListener("blur", release);
  const stopRuler = scrub(ruler), stopGrip = scrub(grip);
  content.addEventListener("click", (e) => {
    if (e.target.closest(".cx-nle-clip, .cx-nle-ruler, .cx-nle-playhead-grip")) return;
    onClear?.();
    onSeek?.(Math.min(spanOf(), timeAt(e.clientX)));
  });

  // A plain mouse wheel only turns up and down: over the timeline that runs it along the cut, unless the lanes themselves need scrolling down.
  node.addEventListener("wheel", (e) => {
    if (e.ctrlKey || e.shiftKey || e.deltaX || !e.deltaY || node.scrollHeight - node.clientHeight > 4) return;          // a zoom, already sideways, or lanes to scroll down (a stray pixel of rounding is not that)
    const at = node.scrollLeft;
    node.scrollLeft += e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    if (node.scrollLeft !== at) e.preventDefault();
  }, { passive: false });

  draw();
  // The ruler follows the width it is given.
  let observer = null;
  if (typeof ResizeObserver !== "undefined") { observer = new ResizeObserver(redraw); observer.observe(node); }
  return {
    node,
    get span() { return spanOf(); },
    get pxPerSecond() { return px; },
    timeAt, markInsert,
    /** The app says "something changed" often (a run's progress, a lost socket). Lanes that look the same are not drawn again: rebuilt clips
     *  under the pointer lose their hover and load their pictures anew, so their borders flicker. */
    setLanes(next = []) {
      const look = JSON.stringify(next);
      lanes = next;
      if (look === shown) return;
      shown = look;
      redraw();
    },
    /** The playhead stays where it is on the screen, or the middle of the view when the playhead is out of sight. */
    setZoom(next) {
      const g = gutter.offsetWidth, w = node.clientWidth, at = node.scrollLeft, x = playhead * px + g - at;
      const keep = x >= g && x <= w ? x : g + (w - g) / 2, time = (at + keep - g) / px;
      px = Math.max(1, next);
      draw();
      node.scrollLeft = Math.max(0, time * px + g - keep);
    },
    /** `follow`: scroll along when the playhead leaves the visible part (while playing). */
    setPlayhead(seconds, follow = false) {
      playhead = seconds;
      if (follow) { const g = gutter.offsetWidth, x = Math.max(0, seconds) * px + g, w = node.clientWidth, at = node.scrollLeft; if (x > at + w - 24 || x < at + g) node.scrollLeft = Math.max(0, x - w * 0.2); }          // read before anything is written
      const to = `translateX(${Math.round(Math.max(0, seconds) * px * 2) / 2}px)`;
      if (head.style.transform !== to) head.style.transform = to;
    },
    destroy() { window.removeEventListener("pointerup", release, true); window.removeEventListener("pointercancel", release, true); window.removeEventListener("blur", release); waits = false; stopRuler(); stopGrip(); stopBar(); disposers.forEach((d) => d()); if (observer) observer.disconnect(); marks.forEach((m) => m.close()); node.remove(); },
  };
});
