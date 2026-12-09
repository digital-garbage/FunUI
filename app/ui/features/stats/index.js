// The words of the live load chip: CPU, RAM against the backend's own limit, card load and card memory. The status chip shows them in place of the backend's name while a backend is connected.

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
