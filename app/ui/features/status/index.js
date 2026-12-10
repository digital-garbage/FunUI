// The chips in the thin strip under the menubar: whether the project is saved, and the backend. While a backend is connected the chip shows its live load (CPU, RAM, GPU, VRAM; the name of the backend is in its tooltip); otherwise it says what is wrong: finding, no backend.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { describe } from "../stats/index.js";

const LABEL = { running: "Backend here", started: "Backend here", remote: "Remote backend" };

export default {
  id: "status",
  mount: "menubar.strip",
  needs: ["project", "api"],
  setup({ host, app }) {
    const put = inPlace(host);
    let state = { phase: "searching" }, was = null, load = null;
    const chip = () => state.phase === "connected" ? loadChip()
      : state.phase === "searching" ? c.chip.neutral({ label: "Finding backend", dot: true })
      : c.chip.danger({ label: "No backend", dot: true });
    const loadChip = () => {
      const name = LABEL[state.how] || "Backend", d = describe(load);
      if (!d) return c.chip.good({ label: name, dot: true });          // no reading yet (or the backend does not answer): the name, as before
      const made = c.chip[d.tone]({ label: d.text, dot: true });
      made.node.title = `${name}. ${d.title}`;
      return made;
    };
    const draw = () => put((app.project.unsaved ? c.chip.warn({ label: "unsaved" }) : c.chip.neutral({ label: "saved" })).node, chip().node);
    const ping = async () => {
      try { state = await app.api.backend(); } catch { state = { phase: "none" }; }
      const now = state.phase === "connected" ? state.where : null;
      if (was && !now) c.toast.warn({ text: "The backend is gone. Projects and media still work; generating waits for a backend (Settings ▸ Backend)." });
      if (now && !was && app.pipeline && app.pipeline.recheck) app.pipeline.recheck().catch(() => {});          // the pipeline's "No backend is connected" is out of date now
      was = now;
      draw();
    };
    let reading = false;
    const readLoad = async () => {
      if (reading || state.phase !== "connected") { if (state.phase !== "connected" && load) { load = null; draw(); } return; }
      reading = true;
      try { load = await app.api.stats(); } catch { load = null; } finally { reading = false; }
      draw();
    };
    draw(); ping().then(readLoad);
    const timers = [setInterval(() => { const now = Boolean(app.project.unsaved); if (now !== saved) { saved = now; draw(); } }, 600), setInterval(ping, 5000), setInterval(readLoad, 2000)];
    let saved = Boolean(app.project.unsaved);
    const off = app.on(() => { saved = Boolean(app.project.unsaved); draw(); });
    return () => { timers.forEach(clearInterval); off(); };
  },
};
