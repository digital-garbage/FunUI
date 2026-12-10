// A collapsible group for the Properties panel (an inset fold). The panel redraws on most edits, so whether a group is open is
// remembered here and a redraw does not close what the person just opened.
import { composer as c } from "../../composer/composer.js";

const opened = new Map();

/** `id`: a stable name for the group. `summary`: one short line shown beside the label while it is closed. `fallback`: open when never touched. */
export const fold = (id, label, rows, summary, fallback = false) => c.inset.fold({ label, summary, open: opened.has(id) ? opened.get(id) : fallback,
  onToggle: (open) => opened.set(id, open), rows: rows.flat().filter(Boolean) });
