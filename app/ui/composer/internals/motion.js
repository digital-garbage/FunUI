// Durations come from the tokens, so "how long" is answered in one place and
// the reduced-motion guard in tokens.css zeroes every one of them at once.

/** "120ms" | "0.12s" | "0" -> milliseconds. */
export function parseDuration(value) {
  const text = String(value ?? "").trim();
  if (!text) return 0;
  const match = /^(-?[\d.]+)(ms|s)?$/.exec(text);
  if (!match) return 0;
  const n = Number(match[1]);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, match[2] === "s" ? n * 1000 : n);
}

export function duration(step = 1) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(`--dur-${step}`);
  return parseDuration(value);
}

export const prefersReducedMotion = () =>
  Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
