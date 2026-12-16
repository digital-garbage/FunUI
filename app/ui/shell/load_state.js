// A visible first-load state for a screen waiting on backend data.
import { composer as c } from "../composer/composer.js";

export function loadState(label) {
  return c.region.stack({ gap: "xs", children: [
    c.spinner.sm({ label }),
    c.hint.default({ text: label }),
  ] });
}
