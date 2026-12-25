// The monitor and its transport: plays the cut, clip after clip, wherever the playhead is. The playhead is the one
// clock: playing moves it, seeking (scrubber, ruler, picking a clip) moves it, and the picture follows it.
import { composer as c } from "../../composer/composer.js";
import { segments, totalSeconds, isVideoClip, isPicture } from "../../shell/scenes.js";
import { viewUrl } from "../../shell/run.js";
import { bin, names } from "../../shell/bin.js";
import { binFile, binVideo, wantCopy } from "../../shell/binvideo.js";

const pad = (n) => String(Math.floor(n)).padStart(2, "0");
export const timecode = (sec, fps) => { const s = Math.max(0, sec), w = Math.floor(s); return [pad(w / 3600), pad((w % 3600) / 60), pad(w % 60), pad((s - w) * (fps || 25))].join(":"); };

export { isPicture };

/** Where a swapped-in longer file should resume: the old position, and whether it was playing. A viewer that had played to the end of the
 *  shorter file carries on into the new part, so a chunk is never shown twice. */
export function resumeAt(video) {
  if (!video) return { time: 0, playing: false };
  const time = video.currentTime || 0;
  const atEnd = video.ended || (Number.isFinite(video.duration) && video.duration > 0 && time >= video.duration - 0.1);
  return { time, playing: atEnd || !video.paused };
}

/** Where a clip's picture comes from: {url, from} (`from` = seconds into the file), or null when there is none yet.
 *  A generated clip is played from its whole render, with the clip's window as the start and the end: nothing is encoded for it and a
 *  trim or a split asks for no new file. The server moves the file's index to the front first, or a browser could not seek in it. */
export function sourceOf(sc, open, dur) {
  if (isVideoClip(sc) && sc.source && sc.source.media_ref && sc.effects && sc.effects.reverse) {          // a browser cannot play backwards: the server cuts and turns it
    const q = new URLSearchParams({ bin: sc.source.media_ref, src_in: String(sc.source_in || 0), dur: String(dur) });
    return { url: `/fun/api/m/render/projects/${encodeURIComponent(open.id)}/preview-segment/${encodeURIComponent(sc.id)}?${q}`, from: 0 };
  }
  if (isVideoClip(sc)) return sc.source && sc.source.media_ref ? { url: binVideo(sc.source.media_ref), from: sc.source_in || 0 } : null;
  const r = (open.scene_renders || {})[sc.id];
  if (!(r && r.media)) return null;
  // `v` names the run that made the file: a file name alone can come to mean another video (an emptied folder starts numbering again),
  // and an address that did not change is neither loaded again by the player nor asked for again by the browser.
  if (isPicture(r.media.filename)) return { url: viewUrl(r.media) + (r.promptId ? `&v=${encodeURIComponent(r.promptId)}` : ""), from: 0, picture: true };          // a picture file is shown as it is, never cut as a clip
  const q = new URLSearchParams({ filename: r.media.filename || "", subfolder: r.media.subfolder || "", type: r.media.type || "output" });
  if (r.promptId) q.set("v", r.promptId);
  if (!(sc.effects && sc.effects.reverse)) { q.set("play", "1"); return { url: `/fun/api/m/render/result?${q}`, from: (r.inSec || 0) + (sc.source_in || 0) }; }
  for (const [k, v] of [["render_in", r.inSec || 0], ["src_in", sc.source_in || 0], ["dur", dur]]) q.set(k, String(v));
  return { url: `/fun/api/m/render/projects/${encodeURIComponent(open.id)}/preview-segment/${encodeURIComponent(sc.id)}?${q}`, from: 0 };
}

/** The clip on screen at `t`: a clip owns [start, end), and at the very end of the cut the last one keeps its final frame. */
export function segmentAt(open, t) {
  const all = segments(open).filter((s) => s.kind === "scene");
  return all.find((s) => t >= s.start - 1e-6 && t < s.start + s.dur - 1e-6)
    || (t > 0 && t >= totalSeconds(open) - 1e-6 ? all.find((s) => Math.abs(s.start + s.dur - t) < 1e-3) : null) || null;
}

/** Why the server refuses this clip for good ("" when it does not, or cannot be asked). */
async function refusal(src) {
  const gone = new AbortController();
  try {
    const res = await fetch(src, { signal: gone.signal });
    return res.status === 400 ? String((await res.json()).detail || "") : "";
  } catch { return ""; } finally { gone.abort(); }          // the headers were enough
}

export default {
  id: "preview",
  mount: "preview",
  needs: ["project", "selection", "playhead", "api"],
  setup({ host, app }) {
    const p = app.project, head = app.playhead, sel = app.selection;
    let retry = { key: "", n: 0 }, retryTimer = null;
    // A clip that fails to load (its file still on its way, the server busy cutting it) is asked for again a few times before it is given up.
    const viewer = c.viewer.media({ kind: "video", empty: "", controls: false, loop: false, onError: () => {
      if (live || !shown || asCopy()) return;
      if (retry.n >= 5) { retryButton.setLabel("Retry preview"); retryButton.node.hidden = false; c.toast.warn({ text: "Preview could not be loaded. Try again when the video is ready." }); return; }
      retryButton.node.hidden = false; retryButton.setLabel("Preparing preview…");
      const key = shown, src = video() && video().src;
      if (src && retry.key !== key) refusal(src).then((why) => {          // a clip the server says it cannot show is not asked for again
        if (!why || shown !== key) return;
        clearTimeout(retryTimer); retry = { key, n: 5 }; retryButton.setLabel("Retry preview"); c.toast.warn({ text: why });
      });
      clearTimeout(retryTimer);
      retryTimer = setTimeout(() => { if (shown !== key) return; retry = { key, n: retry.key === key ? retry.n + 1 : 1 }; shown = ""; sync(); }, 1000 * 2 ** Math.min(retry.n, 3));
    } });
    /** A bin video this browser cannot show plays from a copy the app makes. -> whether that is on its way now. */
    function asCopy() {
      const sc = seg && seg.scene, id = sc && isVideoClip(sc) && sc.source ? sc.source.media_ref : "";
      if (!id || shown !== binFile(id) || !wantCopy(id)) return false;
      shown = ""; sync();
      retryButton.setLabel("Preparing preview…"); retryButton.node.hidden = false;
      return true;
    }
    const retryButton = c.button.sm({ label: "Retry preview", onClick: () => { retry = { key: "", n: 0 }; retryButton.node.hidden = true; shown = ""; sync(); } });
    retryButton.node.hidden = true;
    const empty = c.emptyState.default({ icon: "clapper", title: "No video yet", hint: "Generate a video or add it from Media bin" });
    const lost = c.emptyState.default({ icon: "clapper", title: "This clip's file was deleted", hint: "Remove the clip, or put another file from the Media bin in its place" });
    lost.node.hidden = true;
    const scrub = c.slider.sm({ label: "Playback position", min: 0, max: 1, step: 0.01, onChange: (v) => { if (live) { const lv = video(); if (lv) lv.currentTime = v; } else head.set(v); } });
    const stop = c.iconButton.toolbar({ icon: "stop", label: "Stop", onClick: () => { pause(); if (live) { const lv = video(); if (lv) lv.currentTime = 0; liveTick(); } else head.set(0); } });
    const play = c.iconButton.toolbar({ icon: "play", label: "Play", onClick: () => (playing ? pause() : start()) });
    const time = c.text.sm({ text: timecode(0, 25) });
    host.append(viewer.node, empty.node, lost.node, retryButton.node, scrub.node, c.toolbar.default({ items: [stop, play, time] }).node);
    let framed = 0;          // when the last picture of the video was announced
    let cut = null, moved = false;          // the timer for the end of a clip's window; the same file is on screen for another clip
    let playing = false, shown = null, seg = null, from = 0, quiet = false, frameReady = false;
    let live = null;          // a streaming run's growing video, shown here with this monitor's own transport while the run goes on
    const open = () => p.project;
    const video = () => (viewer.element && viewer.element.tagName === "VIDEO" ? viewer.element : null);          // null while a picture is on screen
    const segAt = (t) => (open() ? segmentAt(open(), t) : null);
    const total = () => (open() ? totalSeconds(open()) : 0);

    function show(next) {
      const ref = next && isVideoClip(next.scene) && next.scene.source ? next.scene.source.media_ref : "";
      const gone = Boolean(ref) && bin.version > 0 && !names.has(ref);       // the browser may still hold the deleted file: it is not played on
      const src = next && !gone ? sourceOf(next.scene, open(), next.dur) : null;
      const key = src ? src.url : gone ? "gone" : "";
      moved = Boolean(src) && from !== src.from;
      from = src ? src.from : 0;                         // another clip of the same render, or its start was moved: the same file from another place
      if (key === shown) return;
      shown = key;
      viewer.node.hidden = !src; empty.node.hidden = Boolean(src) || gone; lost.node.hidden = !gone;
      const turned = frameReady !== Boolean(src);
      frameReady = Boolean(src);
      if (retry.key !== key) { retry = { key, n: 0 }; retryButton.node.hidden = true; clearTimeout(retryTimer); }
      const again = retry.n ? `${src && src.url.includes("?") ? "&" : "?"}try=${retry.n}` : "";      // a new address, so the browser asks again
      viewer.setSource(src ? (src.picture ? src.url + again : `${src.url}${again}#t=${src.from}`) : null, src && src.picture ? "image" : "video");
      if (turned) app.say("preview.frame");          // after the picture is changed: the last clip's video must not be read as this one's clock
      const v = viewer.element;
      if (v) v.addEventListener(src && src.picture ? "load" : "loadedmetadata", () => { if (v === viewer.element) app.say("preview.frame"); });          // its size is known now
      if (v) v.addEventListener(src && src.picture ? "load" : "loadeddata", () => { retryButton.node.hidden = true; retryButton.setLabel("Retry preview"); });
      if (!v || v.tagName !== "VIDEO") return;           // a picture has no clock of its own: the playhead's does the timing
      v.addEventListener("loadedmetadata", () => { if (v === viewer.element && !v.videoWidth) asCopy(); });          // its sound plays, its pictures cannot
      v.addEventListener("loadedmetadata", () => { if (v === viewer.element && from && from >= v.duration) c.toast.warn({ text: "This clip starts past the end of its video. Generate it again." }); });
      const each = (_now, at) => { if (v !== viewer.element) return; framed = performance.now(); onTime(v); lastOf(at); v.requestVideoFrameCallback(each); };
      if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(each);          // the playhead moves together with a new picture: extra redraws between two pictures cost the video frames
      else v.addEventListener("timeupdate", () => onTime(v));
      v.addEventListener("ended", () => { if (playing && seg) head.set(seg.start + seg.dur); });
      if (playing) v.play().catch(() => {});
    }
    // The last picture of a clip's window is on screen: the clip ends before the next one of the file would come up.
    function lastOf(at) {
      const now = seg, frame = 1 / ((open() || {}).frame_rate || 25);
      if (!playing || !now || !at || at.mediaTime + 1.5 * frame < from + now.dur) return;
      clearTimeout(cut); cut = setTimeout(() => { if (playing && seg && seg.id === now.id) head.set(now.start + now.dur); }, 600 * frame);
    }
    function onTime(v) {
      if (!playing || !seg || v !== viewer.element) return;
      const at = Math.max(seg.start, seg.start + v.currentTime - from);
      quiet = true; head.set(Math.min(at, seg.start + seg.dur)); quiet = false;
      if (at >= seg.start + seg.dur - 0.02) head.set(seg.start + seg.dur);     // this clip is done: the next one takes over
    }
    const drawPlay = () => { const say = playing ? "Pause" : "Play"; if (play.node.title === say) return; play.setIcon(playing ? "pause" : "play"); play.node.title = say; };
    function sync() {
      if (live) return liveTick();
      seg = segAt(head.at);
      show(seg);
      head.playing = playing;
      const v = video();
      if (v && seg) {       // the clip's own sound: its volume, nothing when moved to a lane of its own or dropped by the project
        const sc = seg.scene, vol = sc.audio_separated ? 0 : Math.max(0, Math.min(1, sc.audio_volume != null ? +sc.audio_volume : 1));
        if (Number.isFinite(vol) && v.volume !== vol) v.volume = vol;
      }
      if (v && seg && !quiet) {
        const want = from + head.at - seg.start;
        if (Math.abs(v.currentTime - want) > (!playing ? 0.01 : moved ? 0.05 : 0.25)) v.currentTime = want;
        moved = false;
      }
      scrub.setMax(total() || 1);
      scrub.setValue(head.at);
      time.setText(timecode(head.at, open() && open().frame_rate));
      drawPlay();
      if (playing && video()) video().paused && video().play().catch(() => {});
      if (!playing && video()) video().pause();
    }
    // Gaps and clips with no picture have nothing to play, so the clock itself walks the playhead through them.
    const walk = setInterval(() => {
      if (live) return liveTick();
      if (!playing) return;
      const v = video();
      if (seg && v && !v.paused) { if (performance.now() - framed > 150) onTime(v); }       // no picture for a while (a hidden tab), or a browser that does not announce them: timeupdate is too slow to catch a short clip's end
      else head.set(head.at + 0.04);
      if (head.at >= total()) { head.set(Math.min(head.at, total())); pause(); }       // back on the end first: past it there is no clip, and the picture would drop and reload
    }, 40);
    function start() { if (live) { playing = true; const lv = video(); if (lv) lv.play().catch(() => {}); return liveTick(); } if (!total()) return; if (head.at >= total() - 0.02) head.set(0); playing = true; sync(); }
    function pause() { playing = false; if (live) { const lv = video(); if (lv) lv.pause(); return liveTick(); } sync(); }
    async function saveFrame() {
      const blob = await viewer.captureFrame();
      if (!blob) return c.toast.warn({ text: "No frame to save yet." });
      const { problems } = await app.api.uploadMedia([new File([blob], `${(open() || {}).name || "frame"}-${timecode(head.at, 25).replaceAll(":", "-")}.png`, { type: "image/png" })]);
      if (problems && problems.length) return c.toast.warn({ text: problems.join(" ") });
      app.say("media");
      c.toast.good({ text: "Frame saved to the media bin." });
    }
    // Picking a clip puts the playhead at its start, unless the playhead is already inside it.
    const onSelect = () => {
      const s = open() && segments(open()).find((x) => x.kind === "scene" && x.id === sel.focus);
      if (s && !(head.at >= s.start && head.at < s.start + s.dur)) head.set(s.start); else sync();
    };
    sync();
    app.monitor.saveFrame = saveFrame;
    app.monitor.canSaveFrame = () => frameReady;
    app.say("preview.frame");
    app.monitor.size = () => { const v = viewer.element, w = v && (v.videoWidth || v.naturalWidth); return w ? [w, v.videoHeight || v.naturalHeight] : null; };
    app.monitor.look = (look) => viewer.setLook(look);          // the effects feature draws on the picture through this
    // The growing video of a streaming run: { url, n, frames, total } each time it got longer, null when the run is over. A longer file takes
    // the place of the shorter one where the viewer was, playing on if it was playing.
    function liveTick() {
      const v = video();
      const t = v ? v.currentTime || 0 : 0, d = v && Number.isFinite(v.duration) ? v.duration : 0;
      if (v) playing = !v.paused;
      scrub.setMax(d || 1);
      scrub.setValue(t);
      time.setText(`${timecode(t, open() && open().frame_rate)} · live, ${live.frames} of ${live.total} frames`);
      drawPlay();
    }
    app.monitor.live = (next) => {
      if (!next) {
        if (!live) return;
        live = null; playing = false;
        viewer.setSource(null); shown = ""; sync();
        return;
      }
      const first = !live;
      const keep = first ? { time: 0, playing: true } : resumeAt(video());
      live = next;
      shown = "live";
      viewer.node.hidden = false; empty.node.hidden = true; if (!frameReady) { frameReady = true; app.say("preview.frame"); }
      viewer.setSource(next.url, "video");
      const el = video();
      if (!el) return;
      const place = () => { try { if (keep.time && Math.abs(el.currentTime - keep.time) > 0.25) el.currentTime = keep.time; } catch { /* not seekable yet */ } };
      const reveal = () => { el.hidden = false; };
      if (keep.time) el.hidden = true;             // the new file starts at its first frame: shown once it is where the viewer was
      el.addEventListener("loadedmetadata", () => { if (live !== next) return; place(); if (keep.playing) el.play().catch(() => {}); liveTick(); }, { once: true });
      el.addEventListener("canplay", place, { once: true });
      el.addEventListener("seeked", reveal, { once: true });
      setTimeout(reveal, 1500);                                    // never left hidden if the seek event does not come
      for (const ev of ["timeupdate", "play", "pause", "ended"]) el.addEventListener(ev, () => { if (live) liveTick(); });
      liveTick();
    };
    const off = [head.on(sync), app.on((what) => {
      if (what === "select") onSelect();
      else if (what === "play.toggle") (playing ? pause() : start());
      else if (what === "play.start") start();
      else if (what === "play.pause") pause();
      else if (what === "preview.refresh") { shown = ""; sync(); }       // show the clip again from its file
      else if (what === "open") { pause(); head.set(0); }          // another project: nothing carries over
      else { const v = video(); if (playing && seg && v && !v.paused) onTime(v); sync(); }       // the video is the clock while it plays: a playhead left behind on a busy computer would pull it back
    })];
    return () => { clearTimeout(retryTimer); clearTimeout(cut); clearInterval(walk); off.forEach((f) => f()); delete app.monitor.look; delete app.monitor.size; delete app.monitor.live; delete app.monitor.saveFrame; delete app.monitor.canSaveFrame; viewer.destroy(); };
  },
};
