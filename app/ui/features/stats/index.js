// A live chip in the menubar: CPU, RAM against the backend's own limit, card load and card memory. Asked every two seconds while the page is open (a hidden tab is slowed down by the browser itself).
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";

const gb = (n) => (n >= 100 ? Math.round(n) : Math.round(n * 10) / 10);

/** The chip's words and tone for one answer of /api/stats. */
export function describe(s) {
  if (!s || typeof s !== "object") return null;
  const bits = [], tones = [];
  if (typeof s.cpu === "number") bits.push(`CPU ${Math.round(s.cpu)}%`);
  const r = s.ram || {};
  if (r.total_gb) { bits.push(`RAM ${gb(r.used_gb)}/${gb(r.total_gb)} GB`); tones.push(r.used_gb / r.total_gb); }
  const g = s.gpu || {};
  if (typeof g.util === "number") bits.push(`GPU ${Math.round(g.util)}%`);
  if (g.vram_total_gb) { bits.push(`VRAM ${gb(g.vram_used_gb)}/${gb(g.vram_total_gb)} GB`); tones.push(g.vram_used_gb / g.vram_total_gb); }
  if (!bits.length) return null;
  const worst = Math.max(0, ...tones);
  const title = `${r.of === "container" ? "RAM is against this backend's own limit. " : ""}Read from the backend every 2 seconds while this page is open.`;
  return { text: bits.join(" · "), tone: worst > 0.95 ? "danger" : worst > 0.85 ? "warn" : "neutral", title };
}

export default {
  id: "stats",
  mount: "menubar.right",
  needs: ["api"],
  setup({ host, app }) {
    const put = inPlace(host);
    let timer = null, gone = false, busy = false;
    const draw = (s) => {
      const d = describe(s);
      if (!d) return put();
      const chip = c.chip[d.tone]({ label: d.text });
      chip.node.title = d.title;
      put(chip.node);
    };
    const tick = async () => {
      if (gone || busy) return;
      busy = true;
      try { draw(await app.api.stats()); } catch { draw(null); } finally { busy = false; }
    };
    tick();
    timer = setInterval(tick, 2000);
    return () => { gone = true; clearInterval(timer); };
  },
};
