// Buttons.
//
// Every one is focusable with a visible ring -- v4 styled a focus ring for
// inputs and gave buttons none, so keyboard users lost their place the moment
// they tabbed onto one.

import { answered } from "../internals/answered.js";
import { define, lookup } from "../internals/register.js";
import { el } from "../internals/el.js";
import { glyphNode } from "../internals/icons.js";
import { setText } from "../internals/text.js";
import { roving } from "../internals/focus.js";

const TONES = new Set(["neutral", "primary", "good", "danger", "ghost", "plain", "render"]);

function base(size, { label, onClick, tone = "neutral", icon, disabled = false, busy = false, type = "button", title, pressed, expanded, minChars, menu } = {}) {
  if (!TONES.has(tone)) throw new RangeError(`Unknown button tone "${tone}". Known: ${[...TONES].join(", ")}.`);

  const node = el("button", {
    cls: ["cx-btn", `cx-btn-${size}`, `cx-btn-${tone}`, "cx-focusable"],
    attrs: { type, disabled: disabled || busy, title, "aria-busy": busy || undefined, "aria-expanded": expanded === undefined ? undefined : String(Boolean(expanded)),
             // A toggle says so, or a screen reader reads "Assets" the same
             // whether the panel is open or shut. Absent unless the caller
             // passes one: most buttons are not toggles and must not claim to be.
             "aria-pressed": pressed === undefined ? undefined : String(Boolean(pressed)) },
  });
  if (pressed) node.classList.add("cx-on");
  // A label that changes does not change the width, and neither does the ring of a busy button without an icon.
  if (minChars) node.style.minInlineSize = icon ? `${minChars}ch` : `calc(${minChars}ch + 1.25em)`;

  const spinner = el("span", { cls: "cx-btn-spin", attrs: { "aria-hidden": "true" } });
  const glyph = icon ? glyphNode(icon, "cx-btn-icon") : null;
  const text = el("span", { cls: "cx-btn-label", text: label });

  if (glyph) node.appendChild(glyph);
  node.appendChild(text);
  // A button whose own icon is the turning arrows turns that; any other icon gives its place to a small ring, so the button keeps
  // its width. A button of words alone gets the ring after them, never on them.
  const wait = (on) => { if (icon === "refresh") node.classList.toggle("cx-turning", on); else if (on) { if (glyph) glyph.replaceWith(spinner); else text.after(spinner); } else if (glyph) spinner.replaceWith(glyph); else spinner.remove(); };
  if (busy) wait(true);

  if (onClick) node.addEventListener("click", answered(onClick));

  // `menu` = { title, items, onPick }: other ways to do the same thing, behind a small triangle on the button itself (and a right-click).
  if (menu) {
    let open = null;
    const toggle = (e) => {
      e.preventDefault();
      e.stopPropagation();                              // the triangle does not press the button it sits on
      if (open) return open.close("toggle");
      if (node.disabled) return;
      open = lookup("menu", "dropdown")({ anchor: node, items: menu.items, onPick: menu.onPick, onClose: () => { open = null; } });
    };
    const more = el("span", { cls: "cx-btn-more", text: "▾", attrs: { title: menu.title, "aria-hidden": "true" } });
    more.addEventListener("click", toggle);
    node.addEventListener("contextmenu", toggle);
    node.classList.add("cx-btn-has-more");
    node.appendChild(more);
  }

  // Busy and disabled are two independent reasons a button is not clickable, so
  // both are tracked. Deriving the attribute from the constructor's `disabled`
  // meant finishing a busy spell re-enabled a button that had been disabled
  // since -- the later call silently lost to the earlier value.
  let isDisabled = Boolean(disabled);
  let isBusy = Boolean(busy);
  const sync = () => node.toggleAttribute("disabled", isDisabled || isBusy);

  return {
    node,
    setLabel: (value) => setText(text, value),
    setTone(value) {
      if (!TONES.has(value)) throw new RangeError(`Unknown button tone "${value}".`);
      node.classList.remove(`cx-btn-${tone}`);
      tone = value;
      node.classList.add(`cx-btn-${tone}`);
    },
    setBusy(value) {
      isBusy = Boolean(value);
      sync();
      if (isBusy) node.setAttribute("aria-busy", "true"); else node.removeAttribute("aria-busy");
      wait(isBusy);
    },
    setDisabled(value) { isDisabled = Boolean(value); sync(); },
    setPressed(value) {
      node.setAttribute("aria-pressed", String(Boolean(value)));
      node.classList.toggle("cx-on", Boolean(value));
    },
    get disabled() { return isDisabled; },
    get busy() { return isBusy; },
    destroy: () => node.remove(),
  };
}

for (const size of ["xl", "lg", "md", "sm", "menu"]) define("button", size, (props) => base(size, props));

// Icon-only controls take `label` as their accessible name, not as decoration.
// Making it required is the cheapest way to stop a toolbar of unlabelled glyphs.
for (const size of ["md", "sm", "micro", "toolbar"]) {
  define("iconButton", size, ({ icon, label, title, onClick, tone = "ghost", disabled, pressed } = {}) => {
    if (!label) throw new TypeError("iconButton needs a label: it is the accessible name and the tooltip.");
    const node = el("button", {
      cls: ["cx-icon-btn", `cx-icon-btn-${size}`, `cx-btn-${tone}`, "cx-focusable"],
      attrs: {
        type: "button", disabled, title: title || label, "aria-label": label,          // `title`: a longer hint, such as why it is greyed out
        "aria-pressed": pressed === undefined ? undefined : String(Boolean(pressed)),
      },
      children: glyphNode(icon, "cx-btn-icon"),
    });
    let shown = icon;
    if (onClick) node.addEventListener("click", answered(onClick));
    return {
      node,
      setPressed(value) { node.setAttribute("aria-pressed", String(Boolean(value))); },
      // Only when it changes: a caller that sets it on every tick (a player) would otherwise swap the glyph under the pointer between
      // press and release, and the browser then drops the click.
      setIcon(name) { if (name === shown) return; shown = name; node.replaceChildren(glyphNode(name, "cx-btn-icon")); },
      destroy: () => node.remove(),
    };
  });
}

/** A row of buttons where one (or several) stay active: B / I, align, flips. */
define("buttonGroup", "md", ({ items = [], value, onChange, multi = false, label } = {}) => {
  const selected = new Set(multi ? [].concat(value || []) : value == null ? [] : [value]);
  const node = el("div", {
    cls: "cx-btn-group",
    attrs: { role: multi ? "group" : "radiogroup", "aria-label": label },
  });

  const buttons = items.map((item) => {
    const b = el("button", {
      cls: ["cx-btn", "cx-btn-md", "cx-btn-neutral", "cx-focusable"],
      text: item.label,
      attrs: {
        type: "button", title: item.title,
        role: multi ? undefined : "radio",
        "aria-checked": multi ? undefined : String(selected.has(item.value)),
        "aria-pressed": multi ? String(selected.has(item.value)) : undefined,
      },
    });
    b.classList.toggle("cx-on", selected.has(item.value));
    b.addEventListener("click", () => {
      if (multi) selected.has(item.value) ? selected.delete(item.value) : selected.add(item.value);
      else { selected.clear(); selected.add(item.value); }
      sync();
      if (onChange) onChange(multi ? [...selected] : item.value);
    });
    node.appendChild(b);
    return { item, b };
  });

  function sync() {
    for (const { item, b } of buttons) {
      const on = selected.has(item.value);
      b.classList.toggle("cx-on", on);
      if (multi) b.setAttribute("aria-pressed", String(on));
      else b.setAttribute("aria-checked", String(on));
    }
  }

  // One tab stop for the group; arrows move inside it. Otherwise Tab walks
  // every option, which is tedious in a row of eight.
  const stopRoving = roving(node);

  return {
    node,
    get value() { return multi ? [...selected] : [...selected][0]; },
    setValue(next) {
      selected.clear();
      for (const v of multi ? [].concat(next || []) : [next]) if (v != null) selected.add(v);
      sync();
    },
    destroy() { stopRoving(); node.remove(); },
  };
});
