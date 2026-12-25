// A collapsible group for the Properties panel (an inset fold). The panel redraws on most edits, so whether a group is open is
// remembered here and a redraw does not close what the person just opened.
import { composer as c } from "../../composer/composer.js";

let memory = null;
/** The panel says whose groups these are (the open project), so each project keeps its own. */
export const rememberFolds = (m) => { memory = m; };
const opened = new Map();              // used until a project is open

/** `id`: a stable name for the group. `summary`: one short line shown beside the label while it is closed. `fallback`: open when never touched. `actions`: buttons kept in the header. */
export const fold = (id, label, rows, summary, fallback = false, actions = []) => c.inset.fold({ label, summary, actions, open: (memory ? memory.get(id) : opened.get(id)) ?? fallback,
  onToggle: (open) => { opened.set(id, open); if (memory) memory.set(id, open); }, rows: rows.flat().filter(Boolean) });
