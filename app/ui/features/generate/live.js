// A streaming run's video, while it is being made: the file on this computer grows, and this shows the newest copy.
// The same file name is rewritten each time, so a changed `n` is what says "reload"; the playhead and play state are kept.
import { composer as c } from "../../composer/composer.js";
import { viewUrl } from "../../shell/run.js";

/** Where a swapped-in longer file should resume: the old position, and whether it was playing. A viewer that had played to the end of the
 *  shorter file carries on into the new part, so a chunk is never shown twice. */
export function resumeAt(video) {
  if (!video) return { time: 0, playing: false };
  const time = video.currentTime || 0;
  const atEnd = video.ended || (Number.isFinite(video.duration) && video.duration > 0 && time >= video.duration - 0.1);
  return { time, playing: atEnd || !video.paused };
}

export default {
  id: "generate-live",
  mount: "timeline.status",
  needs: ["generate"],
  setup({ app }) {
    // A streaming run's growing video plays in the main preview while the run goes on, and the preview's own picture comes back when it ends.
    const g = app.generate;
    let seen = 0, viewer = null, note = null, box = null, lastSwap = 0, later = null;
    const SETTLE = 4000;              // a longer file replaces the shown one at most this often: a player that reloads every second never gets to play

    function swap(live) {
      if (!viewer) return;
      const keep = resumeAt(viewer.element);
      viewer.setSource(`${viewUrl(live)}&n=${live.n}`, "video");
      const el = viewer.element;
      if (el) {
        const place = () => { try { if (keep.time && Math.abs(el.currentTime - keep.time) > 0.25) el.currentTime = keep.time; } catch { /* not seekable yet */ } };
        const reveal = () => { el.hidden = false; };
        if (keep.time) el.hidden = true;            // the new file starts at its first frame: it is not shown until it has moved to where the viewer was
        const mine = viewer;
        el.addEventListener("loadedmetadata", () => { if (viewer !== mine) return; place(); if (keep.playing || !seen) el.play().catch(() => {}); }, { once: true });   // gone meanwhile: never starts playing unseen
        el.addEventListener("canplay", place, { once: true });
        el.addEventListener("seeked", reveal, { once: true });
        setTimeout(reveal, 1500);                                  // never left hidden if the seek event does not come
      }
      if (note) note.setText(`Live: ${live.frames} of ${live.total} frames so far`);
      seen = live.n;
      lastSwap = Date.now();
    }
    function open(live) {
      const takeover = app.monitor && app.monitor.takeover;
      if (!takeover) return false;
      viewer = c.viewer.media({ src: null, kind: "video", loop: false, empty: "Waiting for the first chunk" });
      viewer.setLook({ fit: "contain" });
      note = c.hint.default({ text: "" });
      box = c.region.stack({ gap: "sm", children: [viewer, note] });
      takeover(box.node);
      swap(live);
      return true;
    }
    function close() {
      clearTimeout(later); later = null;
      const gone = viewer;
      viewer = null; note = null; seen = 0;
      if (gone) gone.destroy();                     // stops the video and lets its file go
      if (box) { box = null; if (app.monitor && app.monitor.takeover) app.monitor.takeover(null); }
    }
    const draw = () => {
      const live = g.state().live;
      if (live && !viewer) { open(live); return; }
      if (live && viewer && live.n !== seen) {
        const wait = SETTLE - (Date.now() - lastSwap);
        const el = viewer.element;
        if (!el || wait <= 0 || el.ended) swap(live);
        else if (!later) later = setTimeout(() => { later = null; const now = g.state().live; if (now && viewer && now.n !== seen) swap(now); }, wait);
      }
      if (!live && viewer) close();
    };
    const off = g.subscribe(draw);
    draw();
    return () => { off(); close(); };
  },
};
