// "Installing": a small card above the Composer button while the backend installs add-ons. It lists each add-on with its state
// (done, installing now, waiting), and for the one running: the stage, the file and the download speed.
// The numbers come from the backend's maintenance state (what pip says), asked once a second only while an install runs.
import { composer as c, anchorNotices } from "../../composer/composer.js";
import { backendSetupNotice } from "./setup.js";

const UNITS = ["B", "kB", "MB", "GB"];
export const size = (n) => { let v = Number(n) || 0, i = 0; while (v >= 1000 && i < UNITS.length - 1) { v /= 1000; i += 1; } return `${i ? v.toFixed(v < 10 ? 1 : 0) : Math.round(v)} ${UNITS[i]}`; };

/** The card's content from the backend's maintenance state; null when nothing installs. */
export function describe(m) {
  if (!m || m.phase === "idle" || m.phase === "failed" || !(m.what || []).length) return null;
  const finished = new Set(m.finished || []), p = m.progress || {};
  const rows = m.what.map((name) => ({ name, state: finished.has(name) ? "done" : name === m.current ? "now" : "waiting" }));
  const stage = m.phase === "restarting" ? "Restarting the backend" : m.phase === "restart_pending" ? "Waiting for the running job, then the backend restarts" : p.stage || "Starting";
  const pct = p.total ? Math.min(100, Math.round((100 * p.done) / p.total)) : null;
  const facts = p.total ? [`${size(p.done)} of ${size(p.total)}`, p.speed ? `${size(p.speed)}/s` : ""].filter(Boolean).join(" · ") : "";
  return { rows, stage, file: m.phase === "installing" ? p.file || "" : "", pct, facts, done: finished.size, total: m.what.length };
}

const MARK = { done: "✓", now: "⬇", waiting: "·" };

export default {
  id: "installs",
  mount: "timeline.status",
  needs: ["api"],
  setup({ host, app }) {
    // The corner card sits above the right end of this row, where the Composer button is.
    const unanchor = anchorNotices(() => { const last = host.lastElementChild; return last ? last.getBoundingClientRect() : null; });
    const stopSetup = backendSetupNotice(app);
    const body = c.region.stack({ gap: "md" });
    let entry = null, state = null, timer = null, closed = false;
    const draw = () => {
      const d = describe(state);
      if (!d) { closed = false; if (entry) { entry.remove(); entry = null; } return; }
      if (closed) return;
      body.set([
        c.region.stack({ gap: "xs", children: d.rows.map((r) => c.text.sm({ text: `${MARK[r.state]}  ${r.name}` })) }),
        c.hint.default({ text: d.stage }),
        ...(d.file ? [c.code.inline({ text: d.file })] : []),
        ...(d.pct !== null ? [c.progress.bar({ value: d.pct, label: d.file || d.stage })] : [c.progress.indeterminate({ label: d.stage })]),
        ...(d.facts ? [c.hint.default({ text: d.facts })] : []),
      ]);
      const title = `Installing add-ons ${d.done}/${d.total}`;
      if (entry) entry.update({ title, body });
      else entry = c.notice.post({ id: "installs", tone: "info", title, body, onClose: () => { entry = null; closed = true; } });      // closed by hand: it stays closed for this install
    };
    const fresh = (m) => { state = m; draw(); };
    const tick = async () => { try { const h = await app.api.health(); fresh(h && h.maintenance); } catch { /* the page's own health watch reports a stopped backend */ } };
    const follow = () => {
      const active = describe(state) && state.phase === "installing";
      if (active && !timer) timer = setInterval(tick, 1000);
      if (!active && timer) { clearInterval(timer); timer = null; }
    };
    const off = app.on ? app.on((what) => { if (what === "installs") { fresh(app.installs && app.installs.state); follow(); } }) : () => {};
    if (app.installs && app.installs.state) { fresh(app.installs.state); follow(); }
    return () => { stopSetup(); off(); unanchor(); if (timer) clearInterval(timer); if (entry) entry.remove(); };
  },
};
