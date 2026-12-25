// A field that is left saves itself, and what it changes may draw its panel again while the mouse button is still down on the next control.
// That control is gone by then: the next field would not get the cursor, and a button would not get its click. The one that took its place gets them.

const CONTROL = "input, textarea, select, button, label, summary, a[href], [role=button], [role=tab], [role=option]";
const FIELD = "input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=color]):not([type=file]):not([type=button]), textarea";

const nameOf = (n) => n.getAttribute("aria-label") || (n.matches("input, textarea, select") ? n.getAttribute("placeholder") || "" : n.textContent.trim());
const alike = (doc, n) => { const name = nameOf(n); return [...doc.querySelectorAll(n.tagName)].filter((x) => nameOf(x) === name); };

/** Watch the page. Returns the function that stops it. */
export function steady(doc = document) {
  const win = doc.defaultView;
  let held = null;                                                     // what the mouse went down on: { node, list place, tag twins }
  const twin = () => {
    if (!held || held.node.isConnected) return null;
    const found = alike(doc, held.node);
    return found.length === held.of ? found[held.at] : null;           // as many as before: the one at the same place is the same control
  };
  const goOn = () => {
    const next = held && held.field ? twin() : null;
    if (next && !next.disabled && (doc.activeElement === doc.body || !doc.activeElement)) next.focus();
  };
  const down = (e) => {
    held = null;
    const node = e.button === 0 && e.target.closest ? e.target.closest(CONTROL) : null, from = doc.activeElement;
    if (!node || !from || from === node || !from.matches(FIELD) || node.contains(from)) return;          // only a field that is being left can cause this
    const list = alike(doc, node);
    held = { node, at: list.indexOf(node), of: list.length, field: node.matches(FIELD) };
    if (held.field) win.setTimeout(goOn, 0);
  };
  const up = (e) => {
    const next = twin(), was = held;
    if (was && was.field) goOn();
    held = null;
    if (!next || was.field || next.disabled || !next.contains(e.target)) return;
    let came = false;
    const seen = () => { came = true; };
    next.addEventListener("click", seen, true);
    win.setTimeout(() => { next.removeEventListener("click", seen, true); if (!came && next.isConnected) next.click(); }, 0);
  };
  doc.addEventListener("mousedown", down, true);
  doc.addEventListener("mouseup", up, true);
  return () => { doc.removeEventListener("mousedown", down, true); doc.removeEventListener("mouseup", up, true); };
}
