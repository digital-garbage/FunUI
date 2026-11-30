// The chips at the far end of the menubar: whether the project is saved, and which backend generates.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";

const LABEL = { running: "Backend here", started: "Backend here", remote: "Remote backend" };

export default {
  id: "status",
  mount: "menubar.right",
  needs: ["project", "api"],
  setup({ host, app }) {
    const put = inPlace(host);
    let state = { phase: "searching" }, was = null;
    const chip = () => state.phase === "connected" ? c.chip.good({ label: LABEL[state.how] || "Backend", dot: true })
      : state.phase === "searching" ? c.chip.neutral({ label: "Finding backend", dot: true })
      : c.chip.danger({ label: "No backend", dot: true });
    const draw = () => put((app.project.unsaved ? c.chip.warn({ label: "unsaved" }) : c.chip.neutral({ label: "saved" })).node, chip().node);
    const ping = async () => {
      try { state = await app.api.backend(); } catch { state = { phase: "none" }; }
      const now = state.phase === "connected" ? state.where : null;
      if (was && !now) c.toast.warn({ text: "The backend is gone. Projects and media still work; generating waits for a backend (Settings ▸ Backend)." });
      was = now;
      draw();
    };
    draw(); ping();
    const timers = [setInterval(() => { const now = Boolean(app.project.unsaved); if (now !== saved) { saved = now; draw(); } }, 600), setInterval(ping, 5000)];
    let saved = Boolean(app.project.unsaved);
    const off = app.on(() => { saved = Boolean(app.project.unsaved); draw(); });
    return () => { timers.forEach(clearInterval); off(); };
  },
};
