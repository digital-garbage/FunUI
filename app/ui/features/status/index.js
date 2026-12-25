// The "Status" button beside Log: a dot for how things are (green: backend connected and the project saved, yellow: unsaved or still
// finding a backend, red: no backend) and, opened, a small card with the project's saving, the backend, and its live load
// (CPU, RAM, GPU, VRAM). It replaces the strip that used to sit under the menubar.
import { composer as c } from "../../composer/composer.js";
import { createReconnect } from "./reconnect.js";

const LABEL = { running: "Here on this computer", started: "Here on this computer", remote: "Remote backend" };
const AWAY_HELP = "The app itself is closed or starting again. Keep this page open: edits you make are saved when it is back. If it does not come back, start it again with funui.";
const gb = (n) => (n >= 100 ? Math.round(n) : Math.round(n * 10) / 10);

/** The live load as rows: [label, text]. Nothing when the backend gave no reading. */
export function loadRows(s) {
  if (!s || typeof s !== "object") return [];
  const rows = [], r = s.ram || {}, g = s.gpu || {};
  if (typeof s.cpu === "number") rows.push(["CPU", `${Math.round(s.cpu)}%`]);
  if (r.total_gb) rows.push(["RAM", `${gb(r.used_gb)} / ${gb(r.total_gb)} GB`]);
  if (typeof g.util === "number") rows.push(["GPU", `${Math.round(g.util)}%`]);
  if (g.vram_total_gb) rows.push(["VRAM", `${gb(g.vram_used_gb)} / ${gb(g.vram_total_gb)} GB`]);
  return rows;
}

export default {
  id: "status",
  mount: "menubar.right",
  needs: ["project", "api"],
  setup({ host, app }) {
    let state = { phase: "searching" }, was = null, load = null, pop = null, reading = false, due = false;
    const body = c.region.stack({ gap: "sm" });
    const tone = () => ["none", "away"].includes(state.phase) ? "danger" : state.phase !== "connected" || app.project.unsaved ? "warn" : "good";
    let mark = null, shown = "";
    const button = c.button.sm({ label: "Status", tone: "neutral", title: "Project saving, backend connection and live load", onClick: () => {
      if (pop) return pop.close();
      pop = c.popover.anchored({ anchor: button, side: "bottom", align: "end", onClose: () => { pop = null; }, narrow: true, body });
      draw(); readLoad();
    } });
    const row = (label, text, hint) => c.settingsRow.default({ label, hint, control: c.text.sm({ text }) });
    const draw = () => {
      if (shown !== tone()) { shown = tone(); if (mark) mark.destroy(); mark = c.dot.default({ tone: shown, label: { danger: state.phase === "away" ? "FunUI does not answer" : "No backend", warn: "Needs attention", good: "All good" }[shown] }); button.node.prepend(mark.node); }
      if (!pop) return;
      const connected = state.phase === "connected";
      const backend = connected ? row("Backend", LABEL[state.how] || "Connected")
        : state.phase === "searching" ? row("Backend", "Finding…")
        : state.phase === "reconnecting" ? row("Backend", "Reconnecting…")
        : state.phase === "away" ? row("FunUI", "Does not answer")
        : row("Backend", "None connected");
      body.set([c.inset.group({ label: "Status", rows: [row("Project", app.project.gone ? "Deleted in another window" : app.project.unsaved ? "Not saved yet" : "Saved"), backend],
        footnote: state.phase === "away" ? AWAY_HELP : connected || state.phase !== "none" ? undefined : "Projects and media still work; generating waits for a backend (Settings ▸ Backend)." }),
        ...(connected && loadRows(load).length ? [c.inset.group({ label: "Backend load", rows: loadRows(load).map(([k, v]) => row(k, v)) })] : [])]);
    };
    if (app.link) app.link.phase = () => state.phase;       // a property of an object: a feature gets its own copy of `app`
    const reconnect = createReconnect({ api: app.api, dom: app.dom, onAnswer: (answer) => take(answer) });
    let soon = null, gone = false, left = 0, silent = 0;          // `left`: when Disconnect was pressed, for that is no news
    const ping = async () => {
      let read; try { read = await app.api.backend(); silent = 0; } catch { silent += 1; read = silent < 2 ? state : { phase: "away", lost: state.lost }; }       // one unanswered look may be a hiccup
      if (!gone) take(read);
    };
    const take = (read) => {
      state = read;
      reconnect.update(state);
      clearTimeout(soon);
      if (state.lost && !state.lost.gave_up) soon = setTimeout(ping, 1000);          // the window counts the tries
      const now = state.phase === "connected" ? state.where : null;
      if (was && !now && !state.lost && Date.now() - left > 15000) c.toast.warn({ text: state.phase === "away" ? `FunUI does not answer. ${AWAY_HELP}` : "The backend is gone. Projects and media still work; generating waits for a backend (Settings ▸ Backend)." });
      const moved = now !== was;
      was = now;
      if (moved && app.api.forgetKept) app.api.forgetKept();
      if (moved) due = Boolean(now);
      const busy = app.pipeline && ((app.pipeline.saving && app.pipeline.saving()) || (app.pipeline.loading && app.pipeline.loading()));       // asked at the next look then
      if (due && !busy && app.pipeline && app.pipeline.recheck) { due = false; app.pipeline.recheck().catch(() => {}); }          // "No backend is connected", or what the last backend had, is out of date now
      if (moved && app.say) app.say("backend");           // came, went, or is another one: what depends on it looks again
      draw();
    };
    const readLoad = async () => {         // the load is read only while the card is open
      if (reading || !pop || state.phase !== "connected") { if (state.phase !== "connected" && load) { load = null; draw(); } return; }
      reading = true;
      try { load = await app.api.stats(); } catch { load = null; } finally { reading = false; }
      draw();
    };
    host.append(button.node);
    draw(); ping();
    let saved = Boolean(app.project.unsaved);
    const timers = [setInterval(() => { const now = Boolean(app.project.unsaved); if (now !== saved) { saved = now; draw(); } }, 600), setInterval(ping, 5000), setInterval(readLoad, 2000)];
    const off = app.on((what) => { if (what === "backend.left") left = Date.now(); saved = Boolean(app.project.unsaved); draw(); });
    return () => { gone = true; clearTimeout(soon); reconnect.close(); timers.forEach(clearInterval); off(); if (pop) pop.close(); button.node.remove(); };
  },
};
