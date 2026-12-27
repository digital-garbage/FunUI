// Quick A/B's result: the clip that was on the scene before and the new one, labelled, side by side.
import { composer as c } from "../../composer/composer.js";
import { viewUrl } from "../../shell/run.js";

/** pairs: [{ before, after, seed, changed, worked, swapped }] media of each scene made and the seed both share ({filename, subfolder, type}); the labels say how the two differ, `changed` that the prompt or the length did too, `worked` that the earlier clip was upscaled or interpolated and its original is gone, `swapped` that its original is shown instead, `scene` its number on the timeline. `back(some)` puts those earlier clips on their scenes again. */
export function showCompare({ pairs, back }) {
  const several = pairs.length > 1;
  const column = (title, media, viewers) => { const v = c.viewer.media({ src: viewUrl(media), kind: "video", loop: true }); v.setLook({ fit: "contain" }); viewers.push(v); return c.region.stack({ gap: "sm", children: [c.label.section({ text: title }), v] }); };
  // Both from the start; two soundtracks at once are noise, so the earlier clip has the sound.
  const both = (viewers) => c.button.sm({ label: "Play both", tone: "primary", title: "Both from the start, with the sound of the clip on the left", onClick: () => viewers.forEach((v, i) => { const m = v.element; if (m) { m.muted = i > 0; m.currentTime = 0; m.play().catch(() => {}); } }) });
  const plays = [];
  const rows = pairs.map((pair) => {
    const { before, after, seed, scene } = pair, viewers = [];
    const split = c.splitPane.h({ size: 50, label: "Resize the two clips", panes: [column("Before: as it was", before, viewers), column(`After: enhancements off, seed ${seed}`, after, viewers)] });
    plays.push(both(viewers));
    if (!several) return split;
    const restore = c.button.sm({ label: "Put the earlier clip back", tone: "neutral", onClick: () => { back([pair]); restore.setDisabled(true); restore.node.title = "The earlier clip is on the scene again."; } });
    return c.region.stack({ gap: "sm", children: [c.toolbar.default({ label: `Scene ${scene}`, items: [c.label.section({ text: `Scene ${scene}` })], trailing: [plays[plays.length - 1], restore] }), split] });
  });
  const win = c.modal.generic({ title: "Quick A/B", size: "xl", body: c.region.stack({ gap: "md", children: [...rows, c.hint.default({ text: pairs.some((x) => x.changed) ? "Same seed, but the prompt or the length was changed since the earlier clip: this shows not only the enhancements. Generate first, then use Quick A/B. The earlier clip is kept in the takes."
    : pairs.some((x) => x.worked) ? "Same seed, but the earlier clip was upscaled or interpolated afterwards and the new one was not: a sharper or smoother picture on the left comes from that too. The new clip is on the scene now, the earlier one is kept in its takes."
    : pairs.some((x) => x.swapped) ? "Both clips come from the same seed and are shown as the model made them, without the upscale or interpolation the earlier one got afterwards; only the enhancements differ; SLA, Compile and Two stages stay as set. The new clip is on the scene now, the earlier one is kept in its takes."
    : "Both clips come from the same seed; only the enhancements differ; SLA, Compile and Two stages stay as set. The new clip is on the scene now, the earlier one is kept in its takes." })] }) });
  win.setFooter({ actions: [...(several ? [] : plays), c.button.sm({ label: several ? "Put all earlier clips back" : "Put the earlier clip back", tone: "neutral", onClick: () => { back(pairs); win.close("done"); } }), c.button.sm({ label: "Close", tone: "ghost", onClick: () => win.close("done") })] });
  return win;
}
