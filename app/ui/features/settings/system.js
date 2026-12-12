// Updates: update, switch branch, restart, roll back. Each is a row that does its thing when pressed.
import { composer as c } from "../../composer/composer.js";

export const system = (app) => function mount() {
  const m = app.maintenance;
  const rows = [["Update", "update", "update"], ["Switch branch", "branch", "switchBranch"], ["Restart backend", null, "restart"], ["Rollback update", "rollback", "rollback"]]
    .map(([label, hint, act]) => ({ hint, node: c.inset.link({ label, note: hint ? "Checking…" : "Reload the server without updating", chevron: false, disabled: Boolean(hint), onClick: () => m[act]() }), act }));
  m.hints().then((h) => rows.forEach((r) => {
    if (!r.hint) return;
    r.node.setDisabled(!h.ok || (r.hint === "rollback" && !h.rollbackOk));
    r.node.setNote(h[r.hint]);
  }));
  return c.inset.group({ rows: rows.map((r) => r.node) });
};
