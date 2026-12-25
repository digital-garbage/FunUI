// The project variables list and shortcut picker.
import { composer as c } from "../../composer/composer.js";

const clone = (x) => JSON.parse(JSON.stringify(x));

/** A name `$name` can find: letters, digits and _ only (accents dropped, other signs become _), and none twice. */
export function variableName(typed, others = []) {
  let name = String(typed || "").normalize("NFD").replace(/\p{M}+/gu, "").trim().replace(/^\$+/, "").replace(/[^A-Za-z0-9_]+/g, "_").replace(/^(?=\d)/, "_");
  if (!/[A-Za-z0-9]/.test(name)) name = name && "name";
  let n = 2, out = name;
  while (out && others.includes(out)) out = `${name}${n++}`;
  return out;
}

/** `$name` → text, filled in at generation. Rows commit on leaving the field; a row left with neither a name nor a value is dropped. */
const varView = new Map();   // "project:row" -> { s, e, top, focus }: each value box's caret and scroll, kept across redraws and tab switches
export function variablesPanel(app, own) {
  const p = app.project, page = c.region.stack({ gap: "xs" });
  let shown = "";
  const keyOf = (i) => `${p.project && p.project.id}:${i}`;
  const track = (t, i) => {
    const save = () => t.isConnected && varView.set(keyOf(i), { s: t.selectionStart, e: t.selectionEnd, top: t.scrollTop, focus: app.dom.focusOn(t) });
    for (const ev of ["keyup", "click", "select", "scroll", "input"]) t.addEventListener(ev, save);
    t.addEventListener("focus", save);
    t.addEventListener("blur", () => queueMicrotask(() => { if (!t.isConnected || t.ownerDocument.activeElement === t) return; const v = varView.get(keyOf(i)); if (v) v.focus = false; }));   // a box taken off the page is not "left"
  };
  const restore = () => page.node.querySelectorAll("textarea").forEach((t, i) => {
    track(t, i);
    const v = varView.get(keyOf(i));
    if (!v) return;
    t.setSelectionRange(v.s, v.e); t.scrollTop = v.top;
    if (v.focus) queueMicrotask(() => { if (t.isConnected) { t.focus({ preventScroll: true }); t.setSelectionRange(v.s, v.e); t.scrollTop = v.top; } });   // after the panel is on the page
  });
  const rows = () => (p.project && p.project.variables) || [];
  const write = (list) => { const next = list.map((v) => ({ name: String(v.name || "").replace(/^\$+/, "").trim(), value: String(v.value || "") })).filter((v) => v.name || v.value);
    if (next.length === list.length) shown = JSON.stringify([p.project && p.project.id, next]);          // the boxes hold it already: building them again would take the focus from the next one
    if (JSON.stringify(next) !== JSON.stringify(rows())) p.setField("variables", next); };
  const freeName = () => { const used = new Set(rows().map((v) => v.name)); let n = 1; while (used.has(n > 1 ? `name${n}` : "name")) n += 1; return n > 1 ? `name${n}` : "name"; };          // two of one name: only the last would count
  const toNew = () => { const names = page.node.querySelectorAll("input"), last = names[names.length - 1]; if (last) { last.focus(); last.select(); } };          // the new row is the last one: its name is ready to be typed
  const draw = () => { shown = JSON.stringify([p.project && p.project.id, rows()]); page.set([
    c.toolbar.default({ items: [c.hint.default({ text: "Write $name in a prompt; it becomes the variable's text when you generate. A name has letters A to Z, digits and _ only." })],
      trailing: [c.button.sm({ label: "+ Add variable", tone: "ghost", disabled: !p.project, onClick: () => { write([...rows(), { name: freeName(), value: "" }]); draw(); toNew(); } })] }),
    c.list.columns({ columns: ["Name", "Value"], empty: "No variables yet.", onRemove: (_, i) => { write(rows().filter((_v, k) => k !== i)); draw(); },
      items: rows().map((v, i) => { const name = c.input.sm({ label: "Name", value: v.name, placeholder: "needs a name", onCommit: (x) => { const l = clone(rows()); l[i].name = variableName(x, l.filter((_, k) => k !== i).map((o) => o.name)); const other = l[i].name !== x; write(l); if (other) name.setValue(l[i].name); } });
        return { label: v.name ? `$${v.name}` : "a variable without a name", cells: [name,
          c.textarea.md({ fold: true, label: "Value", value: v.value, placeholder: "text", onCommit: (x) => { const l = clone(rows()); l[i].value = x; write(l); } })] }; }) }),
  ]); restore(); };
  draw();
  // Between two boxes nothing has the focus for a moment: looked at again once the click or the Tab has arrived.
  let soon = null;
  const look = () => { soon = null; if (!app.dom.typingIn(page.node) && shown !== JSON.stringify([p.project && p.project.id, rows()])) draw(); };
  own(app.on(() => { if (soon === null) soon = setTimeout(look, 0); }));
  own(() => clearTimeout(soon));
  return page;
}

/** A window of the shortcut library; picking one gives back its first trigger. */
export async function pickShortcut(app) {
  let lib; try { lib = await app.api.shortcuts(); } catch (err) { c.toast.warn({ text: err.message }); return null; }
  const all = (lib.shortcuts || []).filter((s) => (s.triggers || []).length);
  if (!all.length) { c.toast.warn({ text: "No shortcuts yet. Add some in the Shortcuts tab." }); return null; }
  return new Promise((resolve) => {
    const items = all.map((s) => ({ id: s.name, label: s.name, hint: (s.replacements || [])[0] || "", keywords: `${s.triggers.join(" ")} ${s.category} ${s.sub_category}`, group: [s.category, s.sub_category].filter(Boolean).join(" › ") }))
      .sort((x, y) => String(x.group).localeCompare(String(y.group)) || String(x.label).localeCompare(String(y.label)));
    let chosen = null;
    const win = c.modal.generic({ title: "Add shortcut", size: "md", onClose: () => resolve(chosen),
      body: c.filterList.md({ items, placeholder: "Search shortcuts", empty: "Nothing matches.", onChange: (id) => { chosen = all.find((s) => s.name === id).triggers[0]; win.close("done"); } }) });
  });
}
