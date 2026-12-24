// What a run is doing, beside Generate: the step it is on, a bar, and how long it has been going (this page's own clock).
import { composer as c } from "../../composer/composer.js";
import { QUEUED, RUNNING } from "../../shell/run.js";

export const elapsed = (ms) => { const s = Math.max(0, Math.floor(ms / 1000)); return `${String(Math.floor(s / 60)).padStart(2, "0")}m ${String(s % 60).padStart(2, "0")}s`; };

export default {
  id: "generate-progress",
  mount: "timeline.status",
  needs: ["generate"],
  setup({ host, app }) {
    const g = app.generate;
    const bar = c.progress.inline({ label: "Generating" });
    bar.setHidden(true);
    host.append(bar.node);
    let since = 0;
    const draw = () => {
      const s = g.state(), working = s.phase === QUEUED || s.phase === RUNNING;
      if (working && !since) since = s.started ? s.started * 1000 : Date.now();
      if (working && s.started) since = s.started * 1000;
      if (!working) since = 0;
      bar.setHidden(!working);
      if (!working) { return; }
      const pr = s.progress;
      bar.setValue(pr && pr.max ? (pr.value / pr.max) * 100 : 0);
      const names = { card: "Waiting for the card: a training, an upscale or another run is using it", load: "Loading model", prepare: "Preparing inputs", sample: "Sampling", decode: "Decoding", post: "Finishing video", save: "Saving", disk_full: "The backend's disk is full: free some room there and the finished result is saved", transfer: "Transferring result" };
      const link = app.backendPhase ? app.backendPhase() : "connected";
      const label = ["none", "away", "reconnecting"].includes(link) ? "The backend does not answer" : s.stopping ? "Stopping" : s.phase === QUEUED ? "Queued" : names[s.node] || "Preparing";
      const turn = app.runner && app.runner.turn && app.runner.turn();       // which scene of a run of several, before what can be cut off
      const other = app.runner && app.runner.elsewhere && app.runner.elsewhere();       // the name of the run's project while another one is open
      const where = (other ? `“${other.length > 24 ? `${other.slice(0, 23).trimEnd()}…` : other}”: ` : "") + (turn && !s.stopping ? `Scene ${turn.scene}, ${turn.left ? `${turn.left} after it` : "the last one"} · ` : "");
      bar.setText(`${where}${label}${pr && pr.max ? ` · Step ${pr.value}/${pr.max}` : ""} · ${elapsed(Date.now() - since)}`);
    };
    const off = g.subscribe(draw);
    const timer = setInterval(() => { if (since) draw(); }, 1000);       // the clock ticks between the backend's messages
    draw();
    return () => { off(); clearInterval(timer); bar.destroy(); };
  },
};
