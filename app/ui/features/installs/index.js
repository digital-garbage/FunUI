// "Installing": a small card above the Composer button while the backend installs add-ons. It lists each add-on with its state
// (done, installing now, waiting), and for the one running: the stage, the file and the download speed.
// The numbers come from the backend's maintenance state (what pip says), asked once a second only while an install runs.
import { composer as c } from "../../composer/composer.js";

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

const STATE = { done: () => c.chip.good({ label: "Done" }), now: () => c.chip.warn({ label: "Installing" }), waiting: () => c.chip.neutral({ label: "Waiting" }) };

export default {
  id: "installs",
  mount: "timeline.status",
  needs: ["api"],
  setup({ host, app }) {
    const button = c.button.sm({ label: "⬇ Installing", tone: "neutral", title: "What the backend is installing", onClick: () => (pop ? pop.close() : open()) });
    button.node.hidden = true;
    host.append(button.node);
    const body = c.region.stack({ gap: "md" });
    let pop = null, shown = false, state = null, timer = null;
    const draw = () => {
      const d = describe(state);
      button.node.hidden = !d;
      if (!d) { shown = false; if (pop) pop.close(); return; }
      button.setLabel && button.setLabel(`⬇ Installing ${d.done}/${d.total}`);
      body.set([
        c.inset.group({ label: "Installing add-ons", rows: d.rows.map((r) => c.settingsRow.default({ label: r.name, control: STATE[r.state]() })) }),
        c.text.sm({ text: d.stage }),
        ...(d.file ? [c.code.inline({ text: d.file })] : []),
        ...(d.pct !== null ? [c.progress.bar({ value: d.pct, label: d.file || d.stage })] : [c.progress.indeterminate({ label: d.stage })]),
        ...(d.facts ? [c.hint.default({ text: d.facts })] : []),
        c.hint.default({ text: "Generate is back when the backend has restarted." }),
      ]);
      if (!shown) { shown = true; open(); }
      if (pop && pop.reposition) pop.reposition();          // the card grows and shrinks with its content: it stays above the button          // opens by itself once per install; the button brings it back
    };
    // Above the Composer button, which always ends the row at the right edge; above this button when it is not there.
    const corner = { getBoundingClientRect: () => { const last = host.lastElementChild; return (last && last !== button.node ? last : button.node).getBoundingClientRect(); } };
    function open() { if (!pop) pop = c.popover.anchored({ anchor: corner, body, side: "top", align: "end", onClose: () => { pop = null; } }); }
    const fresh = (m) => { state = m; draw(); };
    const tick = async () => { try { const h = await app.api.health(); fresh(h && h.maintenance); } catch { /* the page's own health watch reports a stopped backend */ } };
    const follow = () => {
      const active = describe(state) && state.phase === "installing";
      if (active && !timer) timer = setInterval(tick, 1000);
      if (!active && timer) { clearInterval(timer); timer = null; }
    };
    const off = app.on ? app.on((what) => { if (what === "installs") { fresh(app.installs && app.installs.state); follow(); } }) : () => {};
    if (app.installs && app.installs.state) { fresh(app.installs.state); follow(); }
    return () => { off(); if (timer) clearInterval(timer); if (pop) pop.close(); button.node.remove(); };
  },
};
