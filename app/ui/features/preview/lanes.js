// The audio lanes on the monitor: each lane's sound plays while the playhead is inside it and the monitor is playing.
import { composer as c } from "../../composer/composer.js";
import { totalSeconds } from "../../shell/scenes.js";

const view = (m) => `/view?filename=${encodeURIComponent(m.filename || "")}&subfolder=${encodeURIComponent(m.subfolder || "")}&type=${encodeURIComponent(m.type || "output")}`;
const bin = (id) => `/fun/api/media/${encodeURIComponent(id)}/file`;

/** Where a lane's sound comes from, and which part of it plays: {url, from, dur} or null. */
export function laneSource(t, open) {
  if (t.kind === "separated" || t.kind === "detached") {
    const url = t.pinned_bin_ref ? bin(t.pinned_bin_ref) : t.pinned_media && t.pinned_media.filename ? view(t.pinned_media) : null;
    return url && { url, from: t.pinned_in_sec ?? t.source_in_sec ?? 0, dur: t.pinned_dur ?? t.source_dur ?? 0 };
  }
  if (t.media_ref) return { url: bin(t.media_ref), from: t.source_in_sec || 0, dur: t.source_dur != null ? t.source_dur : 86400 };
  return null;
}

/** How loud a lane is `within` seconds after its start: its volume, under its fade in and its fade out. `heard`: how long it is heard at
 *  all, its own length or what is left of the video. The monitor plays at most 1. */
export function laneGain(t, within, heard) {
  const volume = Math.max(0, Math.min(1, t.volume != null ? +t.volume : 1)), fadeIn = +t.fade_in_sec || 0, fadeOut = Math.min(+t.fade_out_sec || 0, heard);
  const rise = fadeIn > 0 ? Math.max(0, Math.min(1, within / fadeIn)) : 1, fall = fadeOut > 0 ? Math.max(0, Math.min(1, (heard - within) / fadeOut)) : 1;
  return volume * rise * fall;
}

export default {
  id: "preview-lanes",
  mount: "preview",
  needs: ["project", "playhead"],
  setup({ app }) {
    const p = app.project, head = app.playhead, pool = new Map(), warned = new Set();
    const stopAll = () => pool.forEach((a) => a.pause());
    function tick() {
      const open = p.project, live = new Set();
      if (open && head.playing) {
        for (const t of open.audio_tracks || []) {
          const src = laneSource(t, open);
          if (!src) continue;
          live.add(t.id);
          let a = pool.get(t.id);
          if (!a) {
            a = new Audio(); a.preload = "auto"; pool.set(t.id, a);
            a.addEventListener("error", () => {
              const source = a.dataset.src;
              if (!source || warned.has(source)) return;
              warned.add(source);
              c.toast.warn({ text: `Could not load the source for ${t.label || "this audio track"}.` });
            });
          }
          if (a.dataset.src !== src.url) { a.dataset.src = src.url; a.src = src.url; }
          const start = t.start_sec || 0, within = head.at - start, inside = within >= 0 && within < src.dur;
          const own = src.dur >= 86400 && Number.isFinite(a.duration) ? a.duration : src.dur;       // a lane with no recorded length: the file's own
          const vol = laneGain(t, within, Math.min(own, totalSeconds(open) - start));
          if (a.volume !== vol && Number.isFinite(vol)) a.volume = vol;
          if (!inside) { if (!a.paused) a.pause(); continue; }
          if (Math.abs(a.currentTime - (src.from + within)) > 0.3) a.currentTime = src.from + within;
          if (a.paused) a.play().catch(() => {});
        }
      }
      for (const [id, a] of pool) if (!live.has(id)) { a.pause(); a.removeAttribute("src"); a.load(); delete a.dataset.src; if (!head.playing) pool.delete(id); }       // not playing: every lane gives its connection back (the 6-per-origin pool)
    }
    const off = [head.on(tick), app.on(() => tick())];
    const timer = setInterval(tick, 200);       // the playhead only moves while playing; this catches pause/stop
    return () => { off.forEach((f) => f()); clearInterval(timer); stopAll(); pool.forEach((a) => { a.removeAttribute("src"); a.load(); }); pool.clear(); };
  },
};
