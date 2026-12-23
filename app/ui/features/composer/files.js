// Files: what FunUI keeps on disk for prompts (the shortcut library, cut words) and the taste keys, to see and delete. As v4's tab.
import { composer as c } from "../../composer/composer.js";
import { loadState } from "../../shell/load_state.js";
import { modelRecords } from "../../shell/rating_keys.js";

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
    let lib, keys = null, keysError = "";
    try { lib = await app.api.libraryFiles(); } catch (err) { return page.set([c.banner.warn({ text: `Could not list the files: ${err.message}` })]); }
    // Stored ratings belong to this client even if the current backend has no steering module.
    try { keys = (await app.api.tasteKeys()).keys || []; } catch (err) { keysError = err.message; }
    const { model: modelName, automatic } = modelRecords(app.pipeline);
    const row = (label, hint, onDelete) => c.settingsRow.default({ label, hint, control: c.button.sm({ icon: "trash", label: "Delete", tone: "danger", onClick: onDelete }) });
    // A key's kinds: one module's learning each. Deleting one kind leaves the key's other kinds as they are.
    const groups = await Promise.all((keys || []).map(async (key) => {
      try { return { key, kinds: (await app.api.tasteKindsOf(key)).kinds || [] }; }
      catch (err) { return { key, error: err.message, kinds: [] }; }
    }));
    const ratings = keysError ? [c.hint.default({ text: `Could not list the ratings: ${keysError}` })] : [];
    const keyBlocks = [];
    for (const { key: k, kinds, error } of groups) {
      const manual = [];
      if (error && automatic(k)) {
        ratings.push(c.hint.default({ text: `Could not list ${k}: ${error}` }));
        continue;
      }
      for (const kd of kinds) {
        if (automatic(k) && kd.kind === "shot_memory") {
          const model = modelName(k) || k;
          ratings.push(row("Shot memory", `For ${model} · ${size(kd.bytes)}`, async () => {
            if (!(await sure("Clear shot memory", `Forget rated and pending layouts for ${model}?`))) return;
            try { await app.api.clearTasteKind(k, kd.kind); } catch (err) { c.toast.warn({ text: err.message }); }
            draw();
          }));
        } else if (automatic(k) && kd.kind === "attention_steering") {
          const model = modelName(k) || k;
          const details = kd.file
            ? `${kd.ratings} ratings · ${kd.observations} observations · ${kd.forecasts} prediction${kd.forecasts === 1 ? "" : "s"} · ${kd.trajectories ?? 0} motion records · ${size(kd.fileBytes)}`
            : "Waiting for the first rating";
          ratings.push(c.settingsRow.default({ label: kd.file || "Attention steering",
            hint: `For ${model} · ${details}`,
            control: c.button.sm({ icon: "trash", label: "Clear ratings", tone: "danger", onClick: async () => {
              if (!(await sure("Clear attention ratings", `Clear stored ratings and pending observations for ${model}? The model file stays untouched.`))) return;
              try { await app.api.clearTasteKind(k, kd.kind); } catch (err) { c.toast.warn({ text: err.message }); }
              draw();
            } }) }));
        } else {
          manual.push(row(kd.title, `${kd.hint} · ${size(kd.bytes)}`, async () => {
            if (!(await sure("Delete what was learned", `Delete “${kd.title}” under “${k}”? The key's other learning stays.`))) return;
            try { await app.api.clearTasteKind(k, kd.kind); } catch (err) { c.toast.warn({ text: err.message }); }
            draw();
          }));
        }
      }
      if (automatic(k) && !manual.length) continue;
      keyBlocks.push(
        c.settingsRow.default({ label: k, hint: "what your ratings taught under this name", control: c.button.sm({ icon: "trash", label: "Delete key", tone: "danger", onClick: async () => {
          if (!(await sure("Delete taste key", `Delete “${k}” and everything it learned?`))) return;
          try { await app.api.deleteTasteKey(k); } catch (err) { c.toast.warn({ text: err.message }); }
          draw();
        } }) }),
        ...manual);
      if (!manual.length) keyBlocks.push(c.hint.default({ text: error ? `Could not list ${k}: ${error}` : "Nothing learned under this key yet." }));
    }
    page.set([
      c.toolbar.default({ items: [c.button.sm({ label: "↻ Refresh", tone: "ghost", onClick: draw })] }),
      c.label.section({ text: "Prompt library" }),
      c.hint.default({ text: lib.dir }),
      ...(lib.files.length ? lib.files.map((f) => row((KNOWN[f.name] || {}).label || f.name, `${KNOWN[f.name] ? `${f.name} · ` : ""}${size(f.size)}`, async () => {
        if (!(await sure("Delete file", (KNOWN[f.name] || {}).lost || `Delete “${f.name}”?`))) return;
        try { await app.api.deleteLibraryFile(f.name); } catch (err) { c.toast.warn({ text: err.message }); }
        draw();
      })) : [c.hint.default({ text: "No files." })]),
      ...(ratings.length ? [c.label.section({ text: "Attention steering ratings" }), ...ratings] : []),
      ...(keyBlocks.length ? [c.label.section({ text: "Taste keys" }), ...keyBlocks] : []),
    ]);
  }
  draw();
  return page;
}
