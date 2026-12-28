// Overlays on the monitor: what is shown at the playhead, drawn over the picture where the render will put it; drag one to move it.
import { composer as c } from "../../composer/composer.js";
import * as ov from "../../shell/overlays.js";
import { clipSpecs } from "../render/clips.js";
import { sizes } from "../../shell/bin.js";
import { viewUrl } from "../../shell/run.js";
import { isPicture } from "../../shell/scenes.js";
import { totalSeconds } from "../../shell/clips.js";
import { sizeOf } from "../../shell/frame_grid.js";

/** The clip whose size the final render gets ("Final render size"): the chosen one, else the first; null when that is the project's own size. */
export function sizingClip(open) {
  if (open.export_size_from === "project") return null;
  const clips = clipSpecs(open);
  return clips.find((x) => open.export_size_from && x.clip_id === open.export_size_from) || clips[0] || null;
}

const shapes = new Map();        // address -> [width, height] of a finished clip; null while the browser reads it, or when it cannot

/** The pipeline's parts, which hold the size when the project has none of its own. */
export const slotsOf = (app) => (app.pipeline && app.pipeline.slots && app.pipeline.slots()) || [];

/** The render's picture in the project's pixels: as wide as the project, in the shape of the clip that gives the render its size. `again` is called when
 *  that shape had to be read first. */
export function frameOf(open, dom, again, slots) {
  const w = open.width || 768, own = sizeOf(open, slots), h = w * own[1] / own[0], clip = sizingClip(open);
  if (!clip) return [w, h];
  let got = clip.bin_media_ref ? sizes.get(clip.bin_media_ref) : null;
  if (!clip.bin_media_ref) {
    const src = viewUrl(clip);
    if (!shapes.has(src)) { shapes.set(src, null); dom.shape(src, isPicture(clip.filename)).then((s) => { shapes.set(src, s); again(); }); }
    got = shapes.get(src);
  }
  return got ? [w, w * got[1] / got[0]] : [w, h];
}

/** An overlay of the project as the kit's stage draws it: plain data, sizes in the picture's own pixels. */
function asItem(o, open) {
  const base = { id: o.id, x: o.x, y: o.y, flipH: o.flip_h, flipV: o.flip_v, opacity: o.opacity };
  if (o.kind === "text") {
    return { ...base, kind: "text", text: o.text, fontSize: o.font_size, color: o.color, family: o.font_family, bold: o.bold, italic: o.italic, align: o.text_align,
      lineSpacing: o.line_spacing, shadow: o.shadow, shadowColor: o.shadow_color, strokeWidth: o.stroke_width, strokeColor: o.stroke_color,
      bg: o.bg_enabled ? { color: o.bg_color, opacity: o.bg_opacity } : null };
  }
  const cw = open.width || 768, wpx = o.width_px != null ? o.width_px : Math.max(8, Math.min(1.5, Math.max(0.05, o.scale ?? 0.35)) * cw);
  return { ...base, kind: "image", src: `/fun/api/media/${encodeURIComponent(o.media_ref || "")}/file`, widthPx: wpx, heightPx: o.keep_aspect === false ? (o.height_px || wpx) : null };
}

export default {
  id: "overlay-monitor",
  mount: "preview",
  needs: ["project", "playhead", "dom"],
  setup({ host, app }) {
    const p = app.project, head = app.playhead;
    let drawn = "";
    /** Up to its end, not at it: the title that starts there has that frame. Only with nothing behind it does it stay while the playhead rests there. */
    const shownAt = (open) => {
      const end = totalSeconds(open), ends = (o) => (o.start_sec || 0) + (o.duration_sec || 0);
      return ov.inStackOrder(open).filter((o) => head.at >= (o.start_sec || 0) - 0.001 && (head.at < ends(o) - 0.001 || (head.at >= end - 0.001 && head.at <= ends(o) + 0.001)));
    };
    const again = () => { drawn = ""; draw(); };
    const stage = c.stage.overlay({
      onMove: (id, to) => p.edit((pr) => ov.update(pr, id, to)),
      onResize: (id, f) => {       // a picture grows by its width, a text by its size
        const o = ov.find(p.project, id), open = p.project;
        if (!o) return;
        const item = asItem(o, open);
        p.edit((pr) => ov.update(pr, id, o.kind === "text" ? { font_size: Math.max(8, Math.round((o.font_size || 42) * f)) }
          : { width_px: Math.max(8, Math.round(item.widthPx * f)), ...(item.heightPx ? { height_px: Math.max(8, Math.round(item.heightPx * f)) } : {}) }));
      },
      onCancel: again,
      onLayout: () => draw(),
    });
    host.append(stage.node);

    function draw() {
      if (stage.busy) return;
      const open = p.project;
      const shown = open ? shownAt(open) : [];
      if (!shown.length || !stage.fit(...frameOf(open, app.dom, () => draw(), slotsOf(app)))) { stage.clear(); drawn = ""; return; }
      const { w, h } = stage.size;
      const key = JSON.stringify([shown, w, h, open.width, open.height]);       // the playhead ticks every frame: rebuild only when what is drawn changes
      if (key === drawn) return;
      drawn = key;
      stage.setItems(shown.map((o) => asItem(o, open)));
    }
    const off = [head.on(draw), app.on(draw)];
    draw();
    return () => { off.forEach((f) => f()); stage.destroy(); };
  },
};
