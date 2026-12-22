// A clip's effects drawn live on the monitor (the render does the real thing; this follows the same geometry): flips, fill, crop,
// zoom ramp, blur, fades. Computed from the playhead, so it tracks scrubbing as well as playing.
import { segments } from "../../shell/scenes.js";
import { frameOf, slotsOf } from "../overlays/monitor.js";

const num = (v, d = 0) => (Number.isFinite(+v) ? +v : d);

/** The zoom scale `within` seconds into a clip of `dur` seconds at `fps`: the ramp from effects.zoom_scale_at. */
export function zoomScale(fx, within, dur, fps) {
  if (fx.zoom !== "in" && fx.zoom !== "out") return 1;
  const n = Math.max(1, Math.round(dur * fps)), ratio = Math.max(0.01, Math.min(0.5, num(fx.zoom_ratio, 0.15)));
  const start = Math.max(0, Math.min(Math.round(num(fx.zoom_start_frame)), n - 1));
  const length = Math.max(1, Math.min(Math.round(num(fx.zoom_frames, Math.min(Math.max(1, Math.floor(n / 4)), 25))), Math.max(1, n - start)));
  const on = Math.max(0, Math.min(Math.floor(within * fps), n - 1)), end = 1 + ratio;
  if (on < start) return fx.zoom === "in" ? 1 : end;
  if (on >= start + length) return fx.zoom === "in" ? end : 1;
  const t = (on - start) / length;
  return fx.zoom === "in" ? 1 + ratio * t : end - ratio * t;
}

/** Where the picture lies in the render's frame, as effects.geometry places it: the crop is of the source, then it is fitted into the frame (or
 *  fills it), then the zoom. -> { frame: the frame's shape, picture: the source's, wide: the source's width in frame widths, cut: [x, y] how much of
 *  each side of it is not seen }, all as parts of 1. `source`, `frame`: [width, height]. */
export function placed(fx, zoom, source, frame) {
  const inset = Math.max(0, Math.min(0.4, num(fx.crop_inset))), keep = 1 - 2 * inset;
  const across = frame[0] / (source[0] * keep), down = frame[1] / (source[1] * keep);
  const k = fx.fit === "fill" ? Math.max(across, down) : Math.min(across, down);
  const wide = source[0] * k / frame[0], high = source[1] * k / frame[1], hid = (size) => Math.max(inset, (1 - 1 / (size * zoom)) / 2);
  return { frame: frame[0] / frame[1], picture: source[0] / source[1], wide, cut: [hid(wide), hid(high)] };
}

/** CSS for the monitor's video: { transform, filter, objectFit, opacity }; with the shapes of the source and of the render's frame known, `box` says
 *  where the picture lies in that frame, and the crop, the fill and the zoom end at its edge. */
export function fxStyle(fx = {}, within = 0, dur = 0, fps = 25, source = null, frame = null) {
  const inset = Math.max(0, Math.min(0.4, num(fx.crop_inset)));
  const zoom = zoomScale(fx, within, dur, fps), known = Boolean(source && frame);
  const scale = zoom * (inset > 0 && !known ? 1 / (1 - 2 * inset) : 1);
  const t = [fx.flip_h ? "scaleX(-1)" : "", fx.flip_v ? "scaleY(-1)" : "", scale !== 1 ? `scale(${scale.toFixed(4)})` : ""].filter(Boolean).join(" ");
  let opacity = 1;
  const fi = num(fx.fade_in), fo = num(fx.fade_out);
  if (fi > 0 && within < fi) opacity = Math.max(0, within / fi);
  if (fo > 0 && dur > 0 && within > dur - fo) opacity = Math.min(opacity, Math.max(0, (dur - within) / fo));
  // The render blurs by 20 pixels of its own frame after the zoom; here that is a share of the frame as it stands on the screen.
  const wide = known ? `calc(min(100cqw, 100cqh * ${(frame[0] / frame[1]).toFixed(5)}) * ${(num(fx.blur) * 20 / frame[0] / zoom).toFixed(6)})` : `${(num(fx.blur) * 8).toFixed(1)}px`;
  return { transform: t, filter: num(fx.blur) > 0 ? `blur(${wide})` : "", objectFit: fx.fit === "fill" ? "cover" : "contain", opacity: opacity < 1 ? opacity.toFixed(3) : "", ...(known ? { box: placed(fx, zoom, source, frame) } : {}) };
}

/** Whether the picture is anything but the whole source fitted into the monitor: only then the frame of the render has to be known. */
const shaped = (fx, source, open) => fx.fit === "fill" || num(fx.crop_inset) > 0 || fx.zoom === "in" || fx.zoom === "out" || num(fx.blur) > 0
  || Math.abs(source[0] / source[1] - (open.width || 768) / (open.height || 512)) > 0.01;

export default {
  id: "preview-fx",
  mount: "preview",
  needs: ["project", "playhead", "monitor", "dom"],
  setup({ host, app }) {
    const p = app.project, head = app.playhead;
    function draw() {
      const open = p.project;
      if (!app.monitor.look) return;        // no monitor on screen: nothing to draw on
      const seg = open && segments(open).find((s) => s.kind === "scene" && head.at >= s.start - 1e-6 && head.at < s.start + s.dur - 1e-6);
      const source = seg && app.monitor.size ? app.monitor.size() : null, fx = seg && seg.scene.effects || {};
      const frame = source && shaped(fx, source, open) ? frameOf(open, app.dom, draw, slotsOf(app)) : null;
      const st = fxStyle(fx, seg ? head.at - seg.start : 0, seg ? seg.dur : 0, seg ? num(seg.scene.fps_mode === "project" ? open.frame_rate : seg.scene.fps, 25) || 25 : 25, source, frame);
      app.monitor.look({ box: st.box || null, transform: st.transform, filter: st.filter, fit: st.objectFit, opacity: st.opacity === "" ? null : st.opacity });
    }
    const off = [head.on(draw), app.on(draw)];
    draw();
    return () => off.forEach((f) => f());
  },
};
