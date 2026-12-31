// What a saved rating says, whichever build wrote it.
const LIKED = new Set(["Great", "Exceptional", "Perfect", "Nailed it", "Missing action", "Missing details", "Wrong details"]);
const DISLIKED = new Set(["Missing quality", "Missing action + quality", "Missing details + quality", "Wrong action", "Wrong action + quality", "Awful"]);

/** "liked" / "disliked" / "" from a saved rating word (numbers: 6+ is liked; "-Just forget it-" is none). */
export function mood(rating) {
  const v = String(rating || "").replace(/\|loved$/, "").trim();
  if (!v || v.startsWith("-")) return "";
  if (/^\d+$/.test(v)) return Number(v) >= 6 ? "liked" : "disliked";
  return LIKED.has(v) ? "liked" : DISLIKED.has(v) || v.toLowerCase().startsWith("disliked") ? "disliked" : "";       // v4's category words, by the sign of their reward
}
