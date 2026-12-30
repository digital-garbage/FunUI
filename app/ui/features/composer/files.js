// Files: what FunUI keeps on this computer, to see and delete: the prompt library, what was learned under each Taste key, and every cache.
import { composer as c } from "../../composer/composer.js";
import { loadState } from "../../shell/load_state.js";
import { forgetTalks, keptTalks } from "../helper/window.js";
import { deleteKey, deleteKind } from "../../shell/rating_keys.js";

const size = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`);

const KNOWN = {
  "shortcuts.json": { label: "Shortcuts", lost: "Delete the whole shortcut library? Every shortcut is lost, in every project." },
  "shortcut_categories.json": { label: "Shortcut categories", lost: "Delete the categories of your shortcuts? The shortcuts stay, without their groups." },
  "shortcut_revolver.json": { label: "Shortcut revolver", lost: "Delete what the shortcut revolver holds? The shortcuts stay." },
  "markers.json": { label: "Cut words", lost: "Delete your cut words? The built-in word is used again." },
};

export function files(app) {
  const page = c.region.stack({ gap: "sm" });
  const sure = (title, message) => c.modal.dialogue({ title, message: `${message} This cannot be undone.`, tone: "danger", confirmLabel: "Delete" }).result;
  async function draw() {
    page.set([loadState("Loading project files from the backend…")]);
    let lib, keys = null, keysError = "", caches = [], cachesError = "";
    try { lib = await app.api.libraryFiles(); } catch (err) { return page.set([c.banner.warn({ text: `Could not list the files: ${err.message}` })]); }
    // Stored ratings belong to this client even if the current backend has no steering module.
    try { keys = (await app.api.tasteKeys()).keys || []; } catch (err) { keysError = err.message; }
    try { caches = (await app.api.caches()).caches || []; } catch (err) { cachesError = err.message; }
    const row = (label, hint, onDelete, name = "Delete") => c.settingsRow.default({ label, hint, control: c.button.sm({ icon: "trash", label: name, tone: "danger", onClick: onDelete }) });
    // A key's kinds: one module's learning each. Deleting one kind leaves the key's other kinds as they are.
    const groups = await Promise.all((keys || []).map(async (key) => {
      try { return { key, kinds: (await app.api.tasteKindsOf(key)).kinds || [] }; }
      catch (err) { return { key, error: err.message, kinds: [] }; }
    }));
    const counted = (kd) => [kd.ratings != null && `${kd.ratings} ratings`, kd.observations != null && `${kd.observations} observations`,
      kd.forecasts != null && `${kd.forecasts} prediction${kd.forecasts === 1 ? "" : "s"}`, kd.trajectories != null && `${kd.trajectories} motion records`].filter(Boolean).join(" · ");
    const keyBlocks = groups.map(({ key, kinds, error }) => c.group.default({ label: `Key: ${key}`, rows: [       // each key's parts stand under its own name
      row(key, "Taste key: what your ratings taught under this name", async () => { if (await deleteKey(app, key)) draw(); }, "Delete key"),
      ...kinds.map((kd) => row(kd.title, [kd.hint, counted(kd), size(kd.bytes)].filter(Boolean).join(" · "), async () => { if (await deleteKind(app, key, kd.kind, kd.title)) draw(); })),
      ...(kinds.length ? [] : [c.hint.default({ text: error ? `Could not list ${key}: ${error}` : "Nothing learned under this key yet." })])] }));
    const talks = keptTalks();
    const drop = async (title, lost, work) => {
      if (!(await sure(`Delete ${title}?`, lost))) return;
      try { await work(); } catch (err) { c.toast.warn({ text: err.message }); }
      draw();
    };
    const cacheRows = [
      ...caches.map((x) => row(x.title, `${x.hint} ${x.files} file${x.files === 1 ? "" : "s"} · ${size(x.size)}`, () => drop(x.title, x.lost, async () => {
        if (x.id === "generated" && app.project) await app.project.flush();            // what is on the timeline is told by the saved project
        await app.api.deleteCache(x.id);
        if (x.id === "generated" && app.say) app.say("files.deleted");            // the open project may have been showing them
      }))),
      ...(talks.ids.length ? [row("Helper conversations", `What you and the Helper wrote, kept in this browser. ${talks.ids.length} project${talks.ids.length === 1 ? "" : "s"} · ${size(talks.size)}`,
        () => drop("Helper conversations", "Delete the Helper's conversations of all projects? Changes the Helper made stay.", () => forgetTalks(app)))] : [])];
    page.set([
      c.toolbar.default({ items: [c.button.sm({ label: "↻ Refresh", tone: "ghost", onClick: draw })] }),
      c.label.section({ text: "Prompt library" }),
      c.hint.default({ text: lib.dir }),
      ...(lib.files.length ? lib.files.map((f) => row((KNOWN[f.name] || {}).label || f.name, `${KNOWN[f.name] ? `${f.name} · ` : ""}${size(f.size)}`, async () => {
        if (!(await sure("Delete file", (KNOWN[f.name] || {}).lost || `Delete “${f.name}”?`))) return;
        try { await app.api.deleteLibraryFile(f.name); } catch (err) { c.toast.warn({ text: err.message }); }
        draw();
      })) : [c.hint.default({ text: "No files." })]),
      ...(keysError ? [c.hint.default({ text: `Could not list the ratings: ${keysError}` })] : []),
      ...(keyBlocks.length ? [c.label.section({ text: "Taste keys" }), ...keyBlocks] : []),
      c.label.section({ text: "Caches on this computer" }),
      ...(cachesError ? [c.hint.default({ text: `Could not list the caches: ${cachesError}` })] : cacheRows.length ? cacheRows : [c.hint.default({ text: "Nothing is kept." })]),
    ]);
  }
  draw();
  return page;
}
