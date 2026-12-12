// A streaming run's video, while it is being made: the file on this computer grows, and this shows the newest copy.
// The same file name is rewritten each time, so a changed `n` is what says "reload"; the playhead and play state are kept.
import { viewUrl } from "../../shell/run.js";

export default {
  id: "generate-live",
  mount: "timeline.status",
  needs: ["generate"],
  setup({ app }) {
    // A streaming run's growing video plays in the main preview, with its own transport, while the run goes on.
    const g = app.generate;
    let seen = 0, lastSwap = 0, later = null;
    const SETTLE = 4000;              // a longer file replaces the shown one at most this often: a player that reloads every second never gets to play
    const monitor = () => (app.monitor && app.monitor.live) || null;
    function swap(live) {
      const show = monitor();
      if (!show) return;
      show({ url: `${viewUrl(live)}&n=${live.n}`, n: live.n, frames: live.frames, total: live.total });
      seen = live.n;
      lastSwap = Date.now();
    }
    function end() {
      clearTimeout(later); later = null;
      if (seen && monitor()) monitor()(null);
      seen = 0;
    }
    const draw = () => {
      const live = g.state().live;
      if (!live) return end();
      if (live.n === seen) return;
      const wait = SETTLE - (Date.now() - lastSwap);
      if (!seen || wait <= 0) swap(live);
      else if (!later) later = setTimeout(() => { later = null; const now = g.state().live; if (now && now.n !== seen) swap(now); }, wait);
    };
    const off = g.subscribe(draw);
    draw();
    return () => { off(); end(); };
  },
};
