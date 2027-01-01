// Scene ratings remain readable strings in project files.
export const FORGET = "-Just forget it-";
/** The words that open the rating line the enhancer is sent (Composer > Enhance > Pass the rating), and what it says for a scene whose rating was forgotten. */
export const RATING_PREFIX = "User rated this enhanced prompt as:";
export const NOT_RATED = "This prompt was not rated.";
export const CHOICES = [
  { value: "10", label: "Liked", hint: "Good result.", h3: "Good result. A small positive update for H3’s prompt and motion adapters." },
  { value: "Great", label: "Great", hint: "With this model it teaches the same as Liked.", h3: "A stronger like for H3’s prompt and motion adapters." },
  { value: "Exceptional", label: "Exceptional", hint: "With this model it teaches the same as Liked.", h3: "The strongest like for H3’s prompt and motion adapters." },
  { value: "1", label: "Disliked", hint: "All aspects were wrong." },
];
/** What the "?" beside a choice says, for the model family that is loaded: only H3 has adapters that tell the likes apart. */
export const hintFor = (choice, family) => (family === "h3" && choice.h3) || choice.hint;
const LEGACY = [
  { value: "Disliked: bad image", label: "Disliked - bad image", hint: "Composition was fine; the picture itself was ruined." },
  { value: "Disliked: bad composition", label: "Disliked - bad composition", hint: "Well drawn, but the shots, layout or movement were wrong." },
];

export const ASPECTS = {
  motion: { label: "Motion", issues: { missing: "Missing motion", little: "Not enough motion", wrong: "Wrong motion", excessive: "Too much motion" } },
  composition: { label: "Composition", issues: { framing: "Poor framing", placement: "Wrong subject placement", camera: "Wrong camera angle", wrong: "Bad composition" } },
  quality: { label: "Visual quality", issues: { blurry: "Blurry details", artifacts: "Visual artifacts", flicker: "Flickering", wrong: "Bad image quality" } },
  adherence: { label: "Prompt adherence", issues: { missing: "Missing requested details", extra: "Unwanted additions", both: "Missing details and unwanted additions" } },
  variability: { label: "Variability", issues: { repetitive: "Too repetitive", inconsistent: "Too much variation" } },
};

export function detailedRating(faults) {
  const labels = Object.entries(ASPECTS).map(([axis, spec]) => spec.issues[faults[axis]]).filter(Boolean);
  return labels.length ? "Disliked: " + labels.join(", ") : "10";
}

export function faultsOf(value) {
  if (value === "Disliked: bad image") return { quality: "wrong" };
  if (value === "Disliked: bad composition") return { composition: "wrong" };
  const labels = String(value || "").slice("Disliked: ".length).split(", ");
  const faults = {};
  for (const [axis, spec] of Object.entries(ASPECTS)) {
    const issue = Object.keys(spec.issues).find((code) => labels.includes(spec.issues[code]));
    if (issue) faults[axis] = issue;
  }
  return Object.keys(faults).length && detailedRating(faults) === value ? faults : null;
}

/** A saved rating as words ("" when there is none). */
export function nameOf(value) {
  const v = String(value || "").replace(/\|loved$/, "").trim();
  if (!v || v === FORGET) return "";
  const hit = CHOICES.find((c) => c.value === v) || LEGACY.find((c) => c.value === v);
  if (hit) return hit.label;
  if (faultsOf(v)) return v.slice("Disliked: ".length);
  return /^\d+$/.test(v) ? `${v}/10` : v;
}

/** What a saved rating teaches the taste store: {rating, axis}; null = it teaches nothing, "clear" = forget. */
export function tasteOf(value) {
  const v = String(value || "").replace(/\|loved$/, "").trim();
  if (!v || v === FORGET) return "clear";
  if (v === "Great" || v === "Exceptional") return { rating: "liked", axis: null, grade: v.toLowerCase() };
  if (v === "Disliked: bad image") return { rating: "disliked", axis: "image" };
  if (v === "Disliked: bad composition") return { rating: "disliked", axis: "composition" };
  const faults = faultsOf(v);
  if (faults) return { rating: "disliked", axis: null, faults };
  if (/^\d+$/.test(v)) return { rating: Number(v) >= 6 ? "liked" : "disliked", axis: null };
  return null;
}
