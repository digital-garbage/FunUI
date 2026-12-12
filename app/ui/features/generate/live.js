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
  setup({ host, app }) {
    const g = app.generate;
    let seen = 0, win = null, viewer = null, note = null, lastSwap = 0, later = null;
    const SETTLE = 4000;              // a longer file replaces the shown one at most this often: a player that reloads every second never gets to play
    const watch = c.button.sm({ label: "Watch live", tone: "ghost", title: "Watch the video while it is being made. It gets longer as chunks finish.", onClick: () => open() });
    watch.node.hidden = true;
    host.append(watch.node);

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
        el.addEventListener("loadedmetadata", () => { if (viewer !== mine) return; place(); if (keep.playing || !seen) el.play().catch(() => {}); }, { once: true });   // a window closed meanwhile must not start playing unseen
        el.addEventListener("canplay", place, { once: true });
        el.addEventListener("seeked", reveal, { once: true });
        setTimeout(reveal, 1500);                                  // never left hidden if the seek event does not come
      }
      if (note) note.setText(`${live.frames} of ${live.total} frames so far`);
      seen = live.n;
      lastSwap = Date.now();
    }
    function open() {
      const live = g.state().live;
      if (!live || win) return;
      viewer = c.viewer.media({ src: null, kind: "video", loop: false, empty: "Waiting for the first chunk" });
      viewer.setLook({ fit: "contain" });
      note = c.hint.default({ text: "" });
      win = c.modal.generic({ title: "Live", size: "xl", body: c.region.stack({ gap: "sm", children: [viewer, note] }),
        onClose: () => { const gone = viewer; win = null; viewer = null; if (gone) gone.destroy(); note = null; seen = 0; clearTimeout(later); later = null; } });
      win.setFooter({ actions: [c.button.sm({ label: "Close", tone: "ghost", onClick: () => win.close("done") })] });
      swap(live);
    }
    const draw = () => {
      const live = g.state().live;
      watch.node.hidden = !live;
      if (live && win && live.n !== seen) {
        const wait = SETTLE - (Date.now() - lastSwap);
        const el = viewer && viewer.element;
        if (!el || wait <= 0 || el.ended) swap(live);
        else if (!later) later = setTimeout(() => { later = null; const now = g.state().live; if (now && win && now.n !== seen) swap(now); }, wait);
      }
      if (!live && win) { win.close("done"); }
    };
    const off = g.subscribe(draw);
    draw();
    return () => { off(); if (win) win.close("done"); watch.destroy(); };
  },
};
