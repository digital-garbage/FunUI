// Updates: update, switch branch, restart, roll back. Each is a row that does its thing when pressed.
import { composer as c } from "../../composer/composer.js";

export const system = (app) => function mount() {
  const m = app.maintenance;
  let going = false;                    // asking git takes a while: a second press meanwhile would ask the same question twice
  const act = async (name, button) => {
    if (going) return;
    going = true; button.setBusy(true);
    try { await m[name](); } finally { going = false; button.setBusy(false); }
  };
  const rows = [["Update", "update", "update", "Update"], ["Switch branch", "branch", "switchBranch", "Switch…"], ["Restart backend", null, "restart", "Restart"], ["Rollback update", "rollback", "rollback", "Roll back"]]
    .map(([label, hint, name, action]) => {
      const button = c.button.sm({ label: action, disabled: Boolean(hint), onClick: () => act(name, button) });
      const row = c.settingsRow.default({ label, ...(hint ? { note: "Checking…" } : { hint: "Reload the server without updating" }), control: button });
      return { hint, button, row };
    });
  m.hints().then((h) => rows.forEach((r) => {
    if (!r.hint) { if (h.noBackend) { r.button.node.disabled = true; r.button.node.title = "No backend connected"; } return; }
    r.button.node.disabled = !h.ok || (r.hint === "rollback" && !h.rollbackOk);
    if (r.hint === "update") r.button.setTone(h.ok && h.updateAvailable ? "good" : "neutral");
    r.row.setNote(h[r.hint]);
  }));
  return c.inset.group({ rows: rows.map((r) => r.row) });
};
