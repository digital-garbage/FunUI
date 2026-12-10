// The corner card: every alert, error, warning and progress note the app has, in one small card instead of rows on the timeline.
//
// `notice.post({ id, tone, title, text, body, action, duration, onClose })` adds an entry, or updates the one with the same id.
// Each entry has an X; a long text is clamped and gets a "View" button that opens all of it in a window. `toast.*` (status.js)
// is a short-lived entry of the same card. `anchorNotices(getRect)` (exported by composer.js) says what the card sits above (the right end of the timeline
// header); without it the card sits in the bottom right corner.

import { define, lookup } from "../internals/register.js";
import { el } from "../internals/el.js";
import { setText } from "../internals/text.js";
import { portal } from "../internals/portal.js";
import { claimFor } from "../internals/zlayer.js";

const LONG = 180;               // characters; more than this (or a line break) is shown clamped, with View
const entries = new Map();      // id -> handle
let card = null, layer = null, getRect = null, frame = 0;
let counter = 0;

const raf = (fn) => (globalThis.requestAnimationFrame || ((f) => setTimeout(f, 16)))(fn);
const caf = (id) => (globalThis.cancelAnimationFrame || clearTimeout)(id);

function place() {
  if (!card) return;
  const r = getRect ? getRect() : null;
  if (r && r.width) {
    card.style.right = `${Math.max(0, window.innerWidth - r.right)}px`;
    card.style.bottom = `${Math.max(0, window.innerHeight - r.top)}px`;
    card.style.maxBlockSize = `calc(${Math.max(0, r.top)}px - 2 * var(--menubar-h) - var(--sp-4))`;          // never taller than the room above what it sits on
  } else { card.style.right = ""; card.style.bottom = ""; card.style.maxBlockSize = ""; }
  frame = raf(place);
}

function cardNode() {
  if (card && card.isConnected) return card;
  card = el("div", { cls: ["cx-toasts", "cx-notices"] });
  layer = claimFor("toast", card);
  card.style.pointerEvents = "auto";
  portal().appendChild(card);
  frame = raf(place);
  return card;
}

function release() {
  if (card && !entries.size) { caf(frame); layer.release(); card.remove(); card = null; }
}

const isLong = (text) => String(text || "").length > LONG || String(text || "").includes("\n");

function view(title, text) {
  lookup("modal", "generic")({ title: title || "Details", size: "md", body: lookup("code", "block")({ text: String(text) }) });
}

define("notice", "post", ({ id, tone = "info", title, text, body, action, duration = 0, onClose } = {}) => {
  const key = id || `n${(counter += 1)}`;
  if (entries.has(key)) { const old = entries.get(key); old.update({ tone, title, text, body, action }); return old; }
  const words = el("p", { cls: "cx-notice-text cx-toast-text" });
  const heading = el("strong", { cls: "cx-notice-title" });
  const slot = el("div", { cls: "cx-notice-body" });
  const buttons = el("div", { cls: "cx-notice-actions" });
  const close = lookup("iconButton", "sm")({ icon: "✕", label: "Dismiss", onClick: () => handle.remove(true) });
  const node = el("div", { cls: ["cx-toast", "cx-notice"], attrs: { role: "status" },
    children: [el("div", { cls: "cx-notice-main", children: [heading, words, slot, buttons] }), el("div", { cls: "cx-notice-x", children: close.node })] });

  let timer = null, shown = { title, text };
  const arm = () => { if (timer) clearTimeout(timer); timer = duration && !isLong(shown.text) ? setTimeout(() => handle.remove(false), duration) : null; };
  const paint = (next) => {
    shown = { title: next.title, text: next.text };
    node.className = `cx-toast cx-notice cx-toast-${next.tone || "info"} cx-notice-${next.tone || "info"}`;
    node.setAttribute("role", next.tone === "danger" ? "alert" : "status");
    heading.hidden = !next.title; if (next.title) setText(heading, next.title);
    words.hidden = !String(next.text ?? "").trim(); setText(words, String(next.text ?? ""));
    words.classList.toggle("cx-notice-clamp", isLong(next.text));
    slot.replaceChildren(...(next.body && next.body.node ? [next.body.node] : []));
    buttons.replaceChildren(...[next.action && next.action.node ? next.action.node : null,
      isLong(next.text) ? lookup("button", "sm")({ label: "View", tone: "ghost", title: "Read all of it", onClick: () => view(next.title, next.text) }).node : null].filter(Boolean));
    buttons.hidden = !buttons.childElementCount;
    arm();
  };
  paint({ tone, title, text, body, action });
  node.addEventListener("pointerenter", () => { if (timer) { clearTimeout(timer); timer = null; } });
  node.addEventListener("pointerleave", () => { if (duration && !timer && !isLong(shown.text)) arm(); });

  const handle = {
    id: key, node,
    update: (next) => paint({ tone, ...next }),
    setText: (value) => paint({ tone, title: shown.title, text: value }),
    remove(byPerson = false) {
      if (!entries.delete(key)) return;
      if (timer) clearTimeout(timer);
      node.remove();
      if (onClose) onClose(byPerson);
      release();
    },
    destroy() { handle.remove(false); },
  };
  entries.set(key, handle);
  cardNode().appendChild(node);
  return handle;
});

/** Say what the card sits above: a function returning a rect (null: the bottom right corner). Returns the function that lets go. */
export function anchorNotices(fn) { getRect = fn; return () => { if (getRect === fn) getRect = null; }; }

export function _resetNotices() { for (const h of [...entries.values()]) h.remove(false); entries.clear(); if (card) { caf(frame); card.remove(); card = null; } }
