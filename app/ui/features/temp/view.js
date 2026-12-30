// Two places a file can be found: the temp folder (everything generated; FunUI clears it when it starts, except for what is on a timeline) and the results folder (what was kept).
// Clicking a file looks at it here; it can be opened in its own tab, or deleted after a question.
import { composer } from "../../composer/composer.js";
import { reach } from "../../shell/api.js";

const ICON = { image: "image", video: "film", audio: "audio" };
const PLACES = [{ value: "temp", label: "Generated" }, { value: "output", label: "Results folder" }];
const counted = (n) => `${n} file${n === 1 ? "" : "s"}`;
const EMPTY = { output: "Nothing in the results folder", temp: "Nothing generated since FunUI started" };
const url = (f, where) => `/view?${new URLSearchParams({ filename: f.filename, subfolder: f.subfolder || "", type: where })}`;
const size = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${Math.round(n / 1024)} KB` : `${(n / 1048576).toFixed(1)} MB`);
const when = (t) => new Date((Number(t) || 0) * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
// A result is stored under a long code: the time it was made says more. A file with a name of its own keeps it.
export const named = (f) => (/^[0-9a-f]{32,}(?![0-9a-z])/i.test(f.filename) ? when(f.mtime) : f.filename);
const id = (f) => `${f.subfolder}/${f.filename}`;

export function mount({ dom, setFooter, close, onDeleted = () => {} }) {
  let where = "temp", files = [], payload = {}, looking = null, selecting = false, grid = null;
  const picked = new Set();
  const body = composer.region.stack({ gap: "md", fill: true, label: "Files" });
  const content = composer.region.stack({ gap: "sm", fill: true, label: "Files in this folder" });
  const viewer = composer.viewer.cover({ onClose: () => { looking = null; content.node.hidden = false; footer(); } });
  const tabs = composer.tabs.underline({ label: "Where to look", value: where, tabs: PLACES, onChange: (v) => { where = v; selecting = false; picked.clear(); viewer.close(); load(); } });
  body.set([tabs, content, viewer]);

  function look(f) {
    looking = f;
    content.node.hidden = true;                // the grid would show through below the picture
    viewer.show({ src: url(f, where), kind: f.kind });
    footer();
  }

  async function remove(f) {
    const ok = await composer.modal.dialogue({ title: "Delete file", tone: "danger", confirmLabel: "Delete",
      message: `Delete “${named(f)}” from ${where === "output" ? "the results folder" : "the generated files"} for good? It does not go to the trash. A clip that shows it loses it; the other takes of that clip stay.` }).result;
    if (!ok) return;
    setFooter({ note: payload.path || "", actions: [composer.button.md({ label: "Deleting…", busy: true })] });
    try { await erase(f); } catch (err) { footer(); return composer.toast.warn({ text: `Could not delete it: ${err.message}` }); }
    viewer.close();
    composer.toast.good({ text: `Deleted “${named(f)}”.` });
    onDeleted();                                // the open project may have been showing it
    load();
  }

  async function erase(f) {
    const res = await reach("/fun/api/temp/delete", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ where, filename: f.filename, subfolder: f.subfolder || "" }) });
    const out = await res.json().catch(() => ({}));
    if (!res.ok || !out.deleted) throw new Error(out.detail || `HTTP ${res.status}`);
  }

  async function removePicked() {
    const list = files.filter((f) => picked.has(id(f)));
    const ok = await composer.modal.dialogue({ title: `Delete ${counted(list.length)}`, tone: "danger", confirmLabel: "Delete",
      message: `Delete ${counted(list.length)} from ${where === "output" ? "the results folder" : "the generated files"} for good? ${list.length === 1 ? "It does not go to the trash. A clip that shows it loses it." : "They do not go to the trash. Clips that show them lose them."}` }).result;
    if (!ok) return;
    let gone = 0, done = 0, why = "";
    const bar = composer.progress.bar({ value: 0, max: list.length, label: "Deleting" });
    const say = composer.text.md({ text: "" });
    const tick = () => { bar.setValue(done); say.setText(`Deleting ${done} of ${list.length}…`); };
    tick();
    content.set([composer.region.stack({ gap: "md", children: [say, bar] })]);
    setFooter({ note: payload.path || "", actions: [composer.button.md({ label: "Deleting…", busy: true })] });
    const queue = [...list];
    const worker = async () => {                // a few at a time: one request per file, and a network drive answers slowly
      for (let f = queue.shift(); f; f = queue.shift()) {
        try { await erase(f); gone += 1; } catch (err) { why = err.message; }
        done += 1; tick();
      }
    };
    await Promise.all([worker(), worker(), worker(), worker()]);
    picked.clear();
    selecting = false;
    (why ? composer.toast.warn : composer.toast.good)({ text: why ? `Deleted ${gone} of ${list.length}. ${why}` : `Deleted ${counted(gone)}.` });
    if (gone) onDeleted();
    load();
  }

  function footer() {
    const all = () => { files.forEach((f) => picked.add(id(f))); grid.setValue([...picked]); footer(); };
    const none = () => { picked.clear(); grid.setValue([]); footer(); };
    setFooter({ note: selecting && !looking ? (picked.size ? `${counted(picked.size)} selected` : "Click the files to delete") : payload.path || "", actions: [
      ...(looking ? [
        composer.button.md({ label: "Open in a tab", onClick: () => dom.openTab(url(looking, where)) }),
        composer.button.md({ label: "Delete", tone: "danger", onClick: () => remove(looking) }),
      ] : selecting ? [
        composer.button.md({ label: "Select all", disabled: picked.size === files.length, onClick: all }),
        composer.button.md({ label: "Deselect all", disabled: !picked.size, onClick: none }),
        composer.button.md({ label: "Delete", tone: "danger", disabled: !picked.size, onClick: removePicked }),
        composer.button.md({ label: "Cancel", onClick: () => { selecting = false; picked.clear(); grid.setValue([]); footer(); } }),
      ] : [composer.button.md({ label: "Select", disabled: !files.length, onClick: () => { selecting = true; footer(); } }), composer.button.md({ label: "Refresh", onClick: load })]),
      composer.button.md({ label: "Close", tone: "primary", onClick: close }),
    ] });
  }

  async function load() {
    looking = null; selecting = false; picked.clear();
    content.set([composer.hint.busy({ text: "Looking…" })]);
    try {
      payload = await (await reach(`/fun/api/temp?where=${where}`, { cache: "no-store" })).json();
    } catch (err) {
      payload = {};
      content.set([composer.banner.danger({ text: `Could not read the folder: ${err.message}` })]);
      return footer();
    }
    files = payload.files || [];
    content.set([files.length
      ? (grid = composer.gallery.adaptive({
          id: "files", cols: 4,
          items: files.map((f) => ({
            id: id(f), label: named(f), title: f.filename, icon: ICON[f.kind] || "image", badge: f.kind === "image" ? null : f.kind,
            hint: `${f.kind} · ${size(Number(f.size) || 0)} · ${when(f.mtime)}`,
            thumb: f.kind === "image" ? url(f, where) : f.kind === "video" ? `/fun/api/m/render/poster?${new URLSearchParams({ filename: f.filename, subfolder: f.subfolder || "", type: where })}` : null,
          })),
          onActivate: (cell) => {
            if (!selecting) return look(files.find((f) => id(f) === cell.id));
            if (!picked.delete(cell.id)) picked.add(cell.id);
            grid.setValue([...picked]); footer();
          },
          onContext: (cell, e) => {
            const f = files.find((x) => id(x) === cell.id);
            composer.menu.context({ x: e.clientX, y: e.clientY, items: [{ id: "look", label: "Look at it" }, { id: "tab", label: "Open in a tab" }, { separator: true }, { id: "del", label: "Delete…", danger: true }],
              onPick: (pick) => ({ look: () => look(f), tab: () => dom.openTab(url(f, where)), del: () => remove(f) })[pick]?.() });
          },
        }))
      : composer.emptyState.default({ icon: "archive", title: EMPTY[where], hint: payload.detail || "" })]);
    footer();
  }

  load();
  return body;
}
