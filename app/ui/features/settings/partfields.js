// The fields of the pipeline's parts (the model's files, the steps, a LoRA's strength) for the search box of the Settings window.
import { familyOf } from "../../shell/frame_grid.js";
import { needsChoice, plain } from "./models.js";
import { labelOf, showing, waiting } from "./wiring.js";

export const partFields = (app) => {
  const ps = app.pipeline;
  let specs = {}, of = null, asking = false;
  const shown = () => (ps.slots() || []).filter((s) => !s.hidden);
  /** Asks once for each model what its parts offer. */
  async function load() {
    const family = familyOf(shown()), nodes = [...new Set(shown().map((s) => s.node))];
    const key = `${family} ${nodes.join(" ")}`;
    if (asking || key === of || !nodes.length || !app.api.describeNodes) return;
    asking = true;
    try { specs = (await app.api.describeNodes(nodes, false, family)).nodes || {}; of = key; } catch { /* asked again at the next search */ } finally { asking = false; }
  }
  /** -> [{id: "@slot|field", label, where}] */
  const list = () => {
    const known = ps.modulesById();
    return shown().flatMap((slot) => {
      const spec = specs[slot.node];
      if (!spec || !(known[slot.module] || needsChoice(slot, spec, false))) return [];
      const where = labelOf(slot, specs, shown()), groups = [...new Set((spec.widgets || []).map((w) => w.group).filter(Boolean))];
      return (spec.widgets || []).filter((w) => !(slot.module && w.name === "enabled") && (!w.group || w.group === groups[0]) && (showing(w, slot, spec) || waiting(w, slot, spec)))
        .map((w) => ({ id: `@${slot.id}|${w.name}`, label: w.label || plain(w.name), where: w.group ? `${where} · ${w.group}` : where }));
    });
  };
  return { load, list };
};
