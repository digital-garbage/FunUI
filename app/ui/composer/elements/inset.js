// Inset groups: the one way settings are laid out (v6 redesign).
//
// `group` is a titled card of rows with seams between them, the macOS Settings
// look, usable anywhere (a window, a docked panel, the Sampler card) instead of
// only inside the Settings window. `fold` is the same card behind a header that
// opens and closes and says in one short line what is inside it, so a long list
// of features reads as a short list of headings until one is opened.

import { define } from "../internals/register.js";
import { el } from "../internals/el.js";
import { markNode } from "../internals/hintmark.js";
import { glyphNode } from "../internals/icons.js";

function rowNodes(rows, where) {
  return rows.map((r) => {
    if (r && r.node && r.node.nodeType === 1) return r.node;
    throw new TypeError(`${where} takes Composer element handles as rows.`);
  });
}

/** Title above, one card of rows, optional footnote beneath. */
define("inset", "group", ({ label, rows = [], footnote } = {}) => {
  const node = el("section", { cls: "cx-inset", children: [
    label ? el("h3", { cls: "cx-inset-title", text: label }) : null,
    el("div", { cls: "cx-inset-rows", children: rowNodes(rows, "inset.group") }),
    footnote ? el("p", { cls: ["cx-hint", "cx-inset-foot"], text: footnote }) : null,
  ].filter(Boolean) });
  return { node, destroy: () => node.remove() };
});

/** A group behind a header: label on the left, a short summary and a chevron on the right. `actions`: buttons that stay in the header, open or closed. */
define("inset", "fold", ({ label, summary, on = false, open = false, rows = [], actions = [], onToggle } = {}) => {
  const node = el("details", { cls: ["cx-inset", "cx-inset-fold", on ? "cx-on" : null], attrs: { open: open || undefined } });
  const sum = el("span", { cls: "cx-inset-sum", text: summary || "" });
  node.append(
    el("summary", { cls: ["cx-inset-head", "cx-focusable"], children: [
      el("span", { cls: "cx-inset-name", text: label }), sum,
      actions.length ? el("span", { cls: "cx-inset-actions", children: rowNodes(actions, "inset.fold actions"), on: { click: (e) => e.preventDefault() } }) : null,
    ].filter(Boolean) }),
    el("div", { cls: "cx-inset-rows", children: rowNodes(rows, "inset.fold") }),
  );
  if (onToggle) node.addEventListener("toggle", () => onToggle(node.open));
  return {
    node,
    get value() { return node.open; },
    setValue: (v) => { node.open = Boolean(v); },
    setSummary: (t) => { sum.textContent = t; },
    destroy: () => node.remove(),
  };
});

/** A list of keyboard shortcuts: a key cap on the left, what it does on the right. rows: [[key, what], ...]; "A / B" shows two caps. */
define("keys", "list", ({ label, rows = [] } = {}) => {
  const caps = (key) => el("span", { cls: "cx-keys-caps", children: String(key).split(" / ").map((k) => el("kbd", { cls: "cx-keycap", text: k })) });
  const node = el("section", { cls: "cx-keys", children: [
    label ? el("h3", { cls: "cx-inset-title", text: label }) : null,
    el("div", { cls: "cx-keys-rows", children: rows.map(([key, what]) => el("div", { cls: "cx-keys-row", children: [caps(key), el("span", { cls: "cx-keys-what", text: what })] })) }),
  ].filter(Boolean) });
  return { node, destroy: () => node.remove() };
});

/** The same small dim "?" the row notes use, as a button of its own (the timeline's key list, for one). */
define("hintMark", "default", ({ label = "Help", title, onClick } = {}) => {
  const node = markNode(label, title || label);
  if (onClick) node.addEventListener("click", onClick);
  return { node, destroy: () => node.remove() };
});

/** A row that opens a page or a window: the label with a note under it, a short value on the right and a chevron. */
define("inset", "link", ({ label, note, value, onClick, danger, id, chevron = true, disabled = false, tone } = {}) => {
  const noteNode = el("span", { cls: "cx-link-note", text: note || "" });
  const valueNode = el("span", { cls: "cx-link-value", text: value == null ? "" : String(value) });
  const node = el("button", { cls: ["cx-link", "cx-focusable", danger ? "cx-danger" : null], attrs: { type: "button" }, children: [
    el("span", { cls: "cx-link-text", children: [el("span", { cls: "cx-link-label", text: label }), noteNode] }),
    valueNode,
    chevron ? glyphNode("chevronRight", "cx-link-chevron") : null,
  ].filter(Boolean) });
  node.disabled = Boolean(disabled);
  if (id) node.dataset.link = id;
  if (tone) node.classList.add(`cx-link-tone-${tone}`);
  node.classList.toggle("cx-link-plain", !note);
  if (onClick) node.addEventListener("click", onClick);
  return {
    node,
    setValue: (v) => { valueNode.textContent = v == null ? "" : String(v); },
    setDisabled: (v) => { node.disabled = Boolean(v); },
    setNote: (t) => { noteNode.textContent = t || ""; node.classList.toggle("cx-link-plain", !t); },
    destroy: () => node.remove(),
  };
});
