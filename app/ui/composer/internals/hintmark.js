// A row's note takes no room of its own: it becomes a small dim "?" beside the label that shows the note on hover or focus, and stays
// open when clicked (a touch screen has no hover). The note's text stays in the row, hidden, so it is still what describes the control.
// Every kit row that has a label and a note (field, settings row, toggle, checkbox) calls this once it is built.
import { el } from "./el.js";
import { lookup } from "./register.js";

const LABELS = ".cx-settings-label, .cx-check-label, .cx-label";

/** The "?" itself, alone: a small dim round button. */
export const markNode = (label, title) => el("button", { cls: ["cx-hintmark", "cx-focusable"], text: "?", attrs: { type: "button", "aria-label": label, title } });

/** A "?" that shows `text()` on hover or focus, and keeps it open when clicked. `close` puts the note away. */
export function hintButton(name, text) {
  let pop = null, pinned = false;
  const close = () => { if (pop) pop.close(); };
  const open = () => {
    const words = text();
    if (pop || !words.trim()) return;
    pop = lookup("popover", "anchored")({ anchor: mark, side: "bottom", align: "start", onClose: () => { pop = null; pinned = false; }, body: { node: el("p", { cls: "cx-hintpop", text: words }), destroy() { this.node.remove(); } } });
  };
  const mark = markNode(`About ${name}`);
  mark.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); if (pinned) close(); else { open(); pinned = true; } });          // a mark inside a toggle's label must not flip the toggle
  mark.addEventListener("pointerenter", open);
  mark.addEventListener("pointerleave", () => { if (!pinned) close(); });
  mark.addEventListener("focus", open);
  mark.addEventListener("blur", () => { if (!pinned) close(); });
  return { node: mark, close };
}

function foldHint(hint) {
  const box = hint.parentElement, label = box && [...box.children].find((n) => n.matches(LABELS));
  if (!box || !label || hint.hidden) return;
  const mark = hintButton(label.textContent, () => hint.textContent).node;
  const line = el("span", { cls: "cx-hintline" });
  label.replaceWith(line);
  line.append(label, mark);
  hint.hidden = true;
}

/** Fold every hint of `node` that sits beside a label into its "?"; a `cx-note` (a state worth reading at once) stays in view. Returns `node`. */
export function foldHints(node) { node.querySelectorAll(".cx-hint:not(.cx-note)").forEach(foldHint); return node; }
