// The corner card: every alert, error, warning and progress note the app has, as ONE menu of one-line rows instead of rows on the timeline.
// A click opens a row to read it in full (one open at a time); the X in the card's corner closes the whole card.
//
// `notice.post({ id, tone, title, text, body, action, duration, onClose })` adds an entry, or updates the one with the same id.
// A row's detail has Dismiss; a long text is scrolls there and gets a "View" button that opens all of it in a window. `toast.*` (status.js)
// is a short-lived entry of the same card, and is seen above an open window (`over`), since it often answers a click made in it. `anchorNotices(getRect)` (exported by composer.js) says what the card sits above (the right end of the timeline
// header); without it the card sits in the bottom right corner.

import { define, lookup } from "../internals/register.js";
import { el } from "../internals/el.js";
import { setText } from "../internals/text.js";
import { portal } from "../internals/portal.js";
import { claimFor, liveCount } from "../internals/zlayer.js";

const LONG = 180;               // characters; more than this (or a line break) is shown clamped, with View
const entries = new Map();      // id -> handle
let card = null, list = null, count = null, layer = null, getRect = null, timer = 0, at = "";
let counter = 0;
const lifted = new Set();       // notes given while a window or a menu was open: the card is above it until they are gone

function lift() {
  if (!card) return;
  if (!liveCount("modal") && !liveCount("popover")) lifted.clear();
  const rung = lifted.size ? "toast" : "notices";
  if (layer.rung === rung) return;
  layer.release(); layer = claimFor(rung, card);
}

// The card stays where its anchor is. Looked at four times a second, and at once while the window or a splitter is moved: measuring on every
// redraw makes the browser lay the page out again beside a playing video.
function place() {
  if (!card || typeof window === "undefined") return;
  lift();
  const r = getRect ? getRect() : null, held = r && r.width;
  const right = held ? `${Math.max(0, Math.min(window.innerWidth - r.right, window.innerWidth - card.offsetWidth))}px` : "";       // on a narrow window it moves right rather than off the left edge
  const bottom = held ? `${Math.max(0, window.innerHeight - r.top)}px` : "";
  const tall = held ? `min(320px, calc(${Math.max(0, r.top)}px - 2 * var(--menubar-h) - var(--sp-4)))` : "";          // never taller than the room above what it sits on
  if (at === right + bottom + tall) return;
  at = right + bottom + tall;
  card.style.right = right; card.style.bottom = bottom; card.style.maxBlockSize = tall;
}
const dragged = (e) => { if (e.buttons) place(); };
function follow(on) {
  clearInterval(timer);
  const page = globalThis.window;
  if (!page) return;
  if (on) timer = setInterval(place, 250);
  const set = (on ? page.addEventListener : page.removeEventListener).bind(page);
  set("resize", place); set("pointermove", dragged);
}

function cardNode() {
  if (card && card.isConnected) return card;
  count = el("span", { cls: "cx-notices-count" });
  list = el("div", { cls: "cx-notices-list" });
  const closeAll = lookup("iconButton", "sm")({ icon: "close", label: "Close all", onClick: () => { for (const h of [...entries.values()]) h.remove(true); } });
  card = el("div", { cls: ["cx-toasts", "cx-notices"], children: [
    el("div", { cls: "cx-notices-head", children: [el("strong", { cls: "cx-notices-title", text: "Notices" }), count, el("span", { cls: "cx-notices-gap" }), closeAll.node] }), list] });
  layer = claimFor("notices", card);
  card.style.pointerEvents = "auto";
  portal().appendChild(card);
  at = ""; follow(true); queueMicrotask(place);          // after its first row is in it
  return card;
}

function release() {
  if (!card) return;
  if (!entries.size) { follow(false); layer.release(); card.remove(); card = null; return; }
  count.textContent = String(entries.size);
  if (entries.size === 1) [...entries.values()][0].open(true);          // one entry left: read it without a click
}

const isLong = (text) => String(text || "").length > LONG || String(text || "").includes("\n");
const sameAsRow = (n) => !n.title;     // a title-less note is its own row label: one element that is a line when closed and the whole text when open

/** All of a note, as a small centred notice in the regular font (the monospace is the Log's). */
function view(title, text, tone) {
  const dot = el("span", { cls: ["cx-notice-dot", `cx-notice-dot-${tone || "info"}`], attrs: { "aria-hidden": "true" } });
  const words = el("p", { cls: "cx-notice-full", text: String(text) });
  lookup("modal", "generic")({ title: title || "Notice", size: "sm", centered: true, body: { node: el("div", { cls: "cx-notice-full-wrap", children: [dot, words] }), destroy() { this.node.remove(); } } });
}

define("notice", "post", ({ id, tone = "info", title, summary, text, body, action, duration = 0, onClose, over = false } = {}) => {
  const key = id || `n${(counter += 1)}`;
  if (entries.has(key)) { const old = entries.get(key); old.update({ tone, title, summary, text, body, action }); return old; }
  const dot = el("span", { cls: "cx-notice-dot", attrs: { "aria-hidden": "true" } });
  const heading = el("strong", { cls: "cx-notice-title" });
  const sum = el("span", { cls: "cx-notice-sum" });
  const head = el("button", { cls: ["cx-notice-head", "cx-focusable"], attrs: { type: "button", "aria-expanded": "false" },
    children: [dot, heading, sum, el("span", { cls: "cx-notice-chev", attrs: { "aria-hidden": "true" } })] });
  const words = el("p", { cls: "cx-notice-text cx-toast-text" });
  const slot = el("div", { cls: "cx-notice-body" });
  const buttons = el("div", { cls: "cx-notice-actions" });
  const detail = el("div", { cls: "cx-notice-detail", children: [words, slot, buttons] });
  const dismiss = lookup("button", "sm")({ label: "Dismiss", tone: "ghost", onClick: () => handle.remove(true) });
  const node = el("div", { cls: ["cx-toast", "cx-notice"], attrs: { role: "status" }, children: [head, detail] });

  let timer = null, shown = { title, text };
  const arm = () => { if (timer) clearTimeout(timer); timer = duration && !isLong(shown.text) ? setTimeout(() => handle.remove(false), duration) : null; };
  const paint = (next) => {
    shown = { title: next.title, text: next.text };
    node.className = `cx-toast cx-notice cx-toast-${next.tone || "info"} cx-notice-${next.tone || "info"}${node.classList.contains("cx-on") ? " cx-on" : ""}`;
    node.setAttribute("role", next.tone === "danger" ? "alert" : "status");
    setText(heading, next.title || String(next.text ?? ""));
    heading.classList.toggle("cx-notice-flow", !next.title);
    heading.classList.toggle("cx-notice-clamp", !next.title && isLong(next.text));
    setText(sum, next.summary || "");
    words.hidden = !String(next.text ?? "").trim() || sameAsRow(next); setText(words, sameAsRow(next) ? "" : String(next.text ?? ""));
    words.classList.toggle("cx-notice-clamp", isLong(next.text) && !sameAsRow(next));
    slot.replaceChildren(...(next.body && next.body.node ? [next.body.node] : []));
    buttons.replaceChildren(...[next.action && next.action.node ? next.action.node : null,
      isLong(next.text) ? lookup("button", "sm")({ label: "View", tone: "ghost", title: "Read all of it", onClick: () => view(next.title, next.text, next.tone) }).node : null, dismiss.node].filter(Boolean));
    arm();
  };
  paint({ tone, title, summary, text, body, action });
  node.addEventListener("pointerenter", () => { if (timer) { clearTimeout(timer); timer = null; } });
  node.addEventListener("pointerleave", () => { if (duration && !timer && !isLong(shown.text)) arm(); });
  const open = (on) => {
    node.classList.toggle("cx-on", on); detail.hidden = !on; head.setAttribute("aria-expanded", String(on));
    if (on) for (const other of entries.values()) if (other !== handle) other.open(false);       // one open at a time
  };
  head.addEventListener("click", () => open(detail.hidden));

  const handle = {
    id: key, node, open,
    update: (next) => paint({ tone, ...next }),
    setText: (value) => paint({ tone, title: shown.title, text: value }),
    remove(byPerson = false) {
      if (!entries.delete(key)) return;
      lifted.delete(key); lift();
      if (timer) clearTimeout(timer);
      node.remove();
      if (onClose) onClose(byPerson);
      release();
    },
    destroy() { handle.remove(false); },
  };
  detail.hidden = true;
  const first = entries.size === 0;
  entries.set(key, handle);
  cardNode(); list.appendChild(node); count.textContent = String(entries.size);
  if (over) lifted.add(key);
  lift();
  if (first) open(true);               // the only entry reads open; with more, each is a line until clicked
  return handle;
});

/** Say what the card sits above: a function returning a rect (null: the bottom right corner). Returns the function that lets go. */
export function anchorNotices(fn) { getRect = fn; return () => { if (getRect === fn) getRect = null; }; }

export function _resetNotices() { for (const h of [...entries.values()]) h.remove(false); }
