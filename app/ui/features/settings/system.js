// Updates: update, switch branch, restart, roll back. Each is a row that does its thing when pressed.
import { composer as c } from "../../composer/composer.js";

export const system = (app) => function mount() {
  const m = app.maintenance;
  const rows = [["Update", "update", "update", "refresh"], ["Switch branch", "branch", "switchBranch", "shuffle"], ["Restart backend", null, "restart", "refresh"], ["Rollback update", "rollback", "rollback", "undo"]]
    .map(([label, hint, act, icon]) => ({ hint, node: c.inset.link({ icon, tone: "neutral", label, note: hint ? "Checking…" : "Reload the server without updating", chevron: false, disabled: Boolean(hint), onClick: () => m[act]() }), act }));
  m.hints().then((h) => rows.forEach((r) => {
    if (!r.hint) return;
    r.node.setDisabled(!h.ok || (r.hint === "rollback" && !h.rollbackOk));
    r.node.setNote(h[r.hint]);
  }));
  return c.inset.group({ rows: rows.map((r) => r.node) });
};
