// Anchored overlays: popovers, menus, tooltips, autocomplete.
//
// v4 had seven copies of measure-flip-clamp-and-dismiss, one per feature. This
// is the one, and everything anchored is built on it.

import { answered } from "../internals/answered.js";
import { define } from "../internals/register.js";
import { el } from "../internals/el.js";
import { glyphNode } from "../internals/icons.js";
import { mount, unmount } from "../internals/portal.js";
import { claimFor } from "../internals/zlayer.js";
import { push } from "../internals/dismiss.js";
import { anchorTo } from "../internals/anchor.js";

function nodeOf(control, where) {
  if (!control) return null;
  if (control.node && control.node.nodeType === 1) return control.node;
  throw new TypeError(`${where} takes a Composer element handle, not a ${typeof control}.`);
}

function floatOn(rung, cls, { anchor, side = "bottom", align = "start", gap = 6, onClose, closeOnOutside = true, keepFocus = false, content, role, label }) {
  const anchorNode = anchor && anchor.node ? anchor.node : anchor;
  const node = el("div", { cls, attrs: { role, "aria-label": label } });
  const layer = claimFor(rung, node);
  if (content) node.append(content);
  // For help beside a text box: a click in here leaves the caret where it is.
  if (keepFocus) node.addEventListener("mousedown", (e) => e.preventDefault());

  // Mounted before measuring: a hidden element measures 0x0 and lands in the
  // corner, which is the classic "my menu appears top-left" bug.
  mount(node);
  if (anchorNode) anchorTo(node, anchorNode, { side, align, gap });

  const reposition = () => { if (anchorNode) anchorTo(node, anchorNode, { side, align, gap }); };
  window.addEventListener("resize", reposition);
  // Capture, because the scroller is usually an ancestor panel, not the window.
  window.addEventListener("scroll", reposition, true);
  // Content that arrives after opening changes the size: placed for the old one, it sat wrong until the next scroll.
  const resized = typeof ResizeObserver === "function" ? new ResizeObserver(reposition) : null;
  if (resized) resized.observe(node);

  const dismissal = push({
    nodes: [node, anchorNode].filter(Boolean),
    closeOnOutside,
    onDismiss: (reason) => handle.close(reason),
  });

  let closed = false;
  const handle = {
    node,
    isOverlay: true,
    reposition,
    close(reason = "manual") {
      if (closed) return;
      closed = true;
      dismissal.release();
      window.removeEventListener("resize", reposition);
      window.removeEventListener("scroll", reposition, true);
      if (resized) resized.disconnect();
      layer.release();
      unmount(node);
      if (onClose) onClose(reason);
    },
    destroy() { handle.close("destroy"); },
  };
  return handle;
}

/** `rung: "tour"` puts a callout above the corner notices, so a note never covers the tour's Next button. `outline` frames the anchor while it is open. */
define("popover", "anchored", ({ body, rung = "popover", wide = false, narrow = false, outline = false, onClose, ...rest } = {}) => {
  const framed = outline ? (rest.anchor && rest.anchor.node) || rest.anchor : null;
  if (framed) framed.classList.add("cx-outlined");
  return floatOn(rung, wide ? "cx-popover cx-popover-wide" : narrow ? "cx-popover cx-popover-narrow" : "cx-popover", { ...rest, onClose: (why) => { if (framed) framed.classList.remove("cx-outlined"); if (onClose) onClose(why); }, content: nodeOf(body, "popover.anchored"), role: "dialog" });
});

/**
 * The rows of a menu. Besides a plain `label`, a row can be:
 *   { heading } / { separator } / { text }   a title, a line, a small note under the rows it belongs to
 *   { checked: true|false }                  a choice that can be on: a check mark, or the empty place for one
 *   { busy: true }                           not known yet: greyed, with a turning mark until setItems brings the answer
 *   { items: [...] }                         a menu of its own that opens beside the row, on hover or a click
 */
function menuList(items, onPick, close) {
  const list = el("div", { cls: "cx-menu", attrs: { role: "menu" } });
  let sub = null, over = null, timer = 0;
  const closeSub = () => { clearTimeout(timer); if (sub) sub.close("parent"); };
  list.closeSub = closeSub;
  const openSub = (row, item) => {
    clearTimeout(timer);
    if (sub && over === row) return;
    closeSub();
    const mine = floatOn("popover", "cx-popover cx-popover-menu", { anchor: row, side: "right", align: "start", gap: 2, role: "menu", label: item.label,
      onClose: () => { row.classList.remove("cx-open"); row.setAttribute("aria-expanded", "false"); inner.closeSub(); if (sub === mine) sub = over = null; } });
    const inner = menuList(item.items, onPick, close);
    mine.node.append(inner);
    mine.node.addEventListener("pointerenter", () => clearTimeout(timer));
    mine.reposition();
    sub = mine; over = row;
    row.classList.add("cx-open");
    row.setAttribute("aria-expanded", "true");
  };
  for (const item of items) {
    if (item.text) { list.append(el("div", { cls: "cx-menu-text", text: item.text })); continue; }
    if (item.heading) { list.append(el("div", { cls: "cx-menu-heading", text: item.heading })); continue; }
    if (item.separator) { list.append(el("div", { cls: "cx-menu-sep", attrs: { role: "separator" } })); continue; }
    const more = Array.isArray(item.items), can = !item.disabled && !item.busy, choice = typeof item.checked === "boolean";
    const row = el("button", {
      cls: ["cx-menu-item", "cx-focusable", item.danger ? "cx-danger" : null],
      attrs: { type: "button", role: choice ? "menuitemcheckbox" : "menuitem", disabled: !can, title: item.title, "aria-checked": choice ? String(item.checked) : undefined,
               "aria-busy": item.busy ? "true" : undefined, "aria-haspopup": more ? "menu" : undefined, "aria-expanded": more ? "false" : undefined },
      children: [
        choice ? el("span", { cls: "cx-menu-check", children: item.checked ? glyphNode("check", "cx-btn-icon") : null }) : null,
        item.icon ? glyphNode(item.icon, "cx-menu-icon") : null,
        el("span", { cls: "cx-menu-label", text: item.label }),
        item.hint ? el("span", { cls: "cx-menu-hint", text: item.hint }) : null,
        item.busy ? el("span", { cls: "cx-btn-spin", attrs: { "aria-hidden": "true" } }) : null,
        more ? glyphNode("chevronRight", "cx-menu-more") : null,
      ].filter(Boolean),
      on: { click: () => { if (more) return void openSub(row, item); close(); if (onPick) onPick(item.id); } },
    });
    // The menu beside a row stays while the pointer crosses another row on its way there.
    row.addEventListener("pointerenter", () => {
      if (more && can && !sub) return void openSub(row, item);
      clearTimeout(timer);
      if (sub && over !== row) timer = setTimeout(() => (more && can ? openSub(row, item) : closeSub()), SUBMENU_GRACE);
    });
    list.append(row);
  }
  return list;
}

/** ms a side menu stays open after the pointer moved onto another row. */
const SUBMENU_GRACE = 220;

/** Puts the rows into an open menu; `setItems` swaps them while it is open, for what was not known when it opened. */
function fillMenu(handle, items, pick) {
  const onPick = answered(pick);
  let list = null;
  handle.setItems = (next) => {
    if (list) { list.closeSub(); list.remove(); }
    list = menuList(next || [], onPick, () => handle.close("picked"));
    handle.node.append(list);
    handle.reposition();
  };
  handle.closeSub = () => list && list.closeSub();
  handle.setItems(items);
  return handle;
}

define("menu", "dropdown", ({ items = [], onPick, onClose, ...rest } = {}) => {
  const handle = floatOn("popover", "cx-popover cx-popover-menu", {
    ...rest, role: "menu",
    content: null, onClose: (why) => { handle.closeSub(); if (onClose) onClose(why); },
  });
  return fillMenu(handle, items, onPick);
});

/**
 * Right-click menu: anchored to a POINT rather than an element.
 *
 * The anchor is a stand-in object with only getBoundingClientRect, because that
 * is all anchorTo needs. It is not a node, so it never reaches the dismiss stack
 * -- that filters to things that can answer "was the click inside me".
 */
define("menu", "context", ({ x = 0, y = 0, items = [], onPick, onClose } = {}) => {
  const point = { getBoundingClientRect: () => ({ x, y, width: 0, height: 0, top: y, left: x, right: x, bottom: y }) };
  const handle = floatOn("popover", "cx-popover cx-popover-menu", {
    anchor: point, role: "menu", onClose: (why) => { handle.closeSub(); if (onClose) onClose(why); },
  });
  return fillMenu(handle, items, onPick);
});

/**
 * A real tooltip. v4 used the native title attribute everywhere, which cannot be
 * styled, cannot be triggered by keyboard focus, and waits about a second.
 */
define("tooltip", "default", ({ anchor, text, side = "top", trigger = true } = {}) => {
  const anchorNode = anchor && anchor.node ? anchor.node : anchor;
  let live = null;

  const show = () => {
    if (live) return;
    live = floatOn("popover", "cx-tooltip", {
      anchor: anchorNode, side, align: "center", gap: 6, closeOnOutside: false,
      content: el("span", { text }), role: "tooltip",
    });
  };
  const hide = () => { if (live) { live.close("hide"); live = null; } };

  if (trigger && anchorNode) {
    anchorNode.addEventListener("pointerenter", show);
    anchorNode.addEventListener("pointerleave", hide);
    anchorNode.addEventListener("focus", show);
    anchorNode.addEventListener("blur", hide);
  }

  return {
    node: anchorNode || el("span"),
    isOverlay: true,
    show, hide,
    destroy() {
      hide();
      if (trigger && anchorNode) {
        anchorNode.removeEventListener("pointerenter", show);
        anchorNode.removeEventListener("pointerleave", hide);
        anchorNode.removeEventListener("focus", show);
        anchorNode.removeEventListener("blur", hide);
      }
    },
  };
});

/**
 * Completion under a field. This is the one overlay that must outrank modals --
 * it opens from a field that is usually inside one.
 */
define("autocomplete", "default", ({ input, source, onPick, minChars = 1 } = {}) => {
  const field = input && input.node ? input.node : input;
  let live = null;
  let index = -1;
  let current = [];

  const close = () => { if (live) { live.close("hide"); live = null; } index = -1; };

  const draw = (items) => {
    current = items;
    if (!items.length || !field.isConnected) { close(); return; }       // a box that was just redrawn has no place to open at
    if (!live) {
      live = floatOn("autocomplete", "cx-popover cx-autocomplete", {
        anchor: field, side: "bottom", align: "start", gap: 2,
        role: "listbox", onClose: () => { live = null; },
      });
    }
    live.node.replaceChildren();
    items.forEach((item, i) => {
      live.node.append(el("button", {
        cls: ["cx-menu-item", i === index ? "cx-on" : null],
        attrs: { type: "button", role: "option", "aria-selected": String(i === index), title: item.hint ? `${item.label}: ${item.hint}` : undefined },
        children: [
          el("span", { cls: "cx-menu-label", text: item.label }),
          item.hint ? el("span", { cls: "cx-menu-hint", text: item.hint }) : null,
        ].filter(Boolean),
        on: { mousedown: (e) => e.preventDefault(),          // the cursor stays in the field, so typing goes on where it was
              click: () => { if (onPick) onPick(item); close(); } },
      }));
    });
    live.reposition();
  };

  const onInput = () => {
    const q = field.value || "";
    if (q.length < minChars) { close(); return; }
    index = -1;
    draw(source ? source(q) : []);
  };

  const onKeyDown = (e) => {
    if (!live) return;
    if (e.key === "ArrowDown") { e.preventDefault(); index = Math.min(index + 1, current.length - 1); draw(current); }
    else if (e.key === "ArrowUp") { e.preventDefault(); index = Math.max(index - 1, 0); draw(current); }
    else if ((e.key === "Enter" && index >= 0) || (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey)) {
      // Tab takes the highlighted suggestion, or the first one; it is a plain Tab only when nothing is offered.
      e.preventDefault(); if (onPick) onPick(current[Math.max(index, 0)]); close();
    }
  };

  if (field) {
    field.addEventListener("input", onInput);
    field.addEventListener("keydown", onKeyDown);
  }

  return {
    node: field || el("span"),
    isOverlay: true,
    close,
    destroy() {
      close();
      if (field) {
        field.removeEventListener("input", onInput);
        field.removeEventListener("keydown", onKeyDown);
      }
    },
  };
});

/** A button whose second half opens a menu. */
define("splitButton", "md", ({ label, onClick, items = [], onPick, tone = "neutral" } = {}) => {
  const main = el("button", { cls: ["cx-btn", "cx-btn-md", `cx-btn-${tone}`, "cx-focusable"],
    text: label, attrs: { type: "button" }, on: { click: onClick } });
  const arrow = el("button", { cls: ["cx-btn", "cx-btn-md", `cx-btn-${tone}`, "cx-split-arrow", "cx-focusable"],
    text: "▾", attrs: { type: "button", "aria-label": `${label} options`, "aria-haspopup": "menu" } });

  let menu = null;
  arrow.addEventListener("click", () => {
    if (menu) { menu.close("toggle"); menu = null; return; }
    menu = floatOn("popover", "cx-popover cx-popover-menu", {
      anchor: arrow, side: "bottom", align: "end", onClose: () => { if (menu) menu.closeSub(); menu = null; },
    });
    fillMenu(menu, items, onPick);
  });

  const node = el("div", { cls: "cx-split-btn", children: [main, arrow] });
  return { node, destroy() { if (menu) menu.close("destroy"); node.remove(); } };
});
