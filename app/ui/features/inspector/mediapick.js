// The media bin as a choice, for fields that need one picture or several: a window listing what is in it.
import { composer as c } from "../../composer/composer.js";

import { bin, learn, names } from "../../shell/bin.js";
import { matchesText } from "../media/find.js";

let asked = false;

export async function look(api) {
  const list = (await api.media()).media || [];
  learn(list);
  return list;
}

/** The names behind some ids; looks the bin up once if any are not known yet, then says so with `again`. */
export function namesOf(ids, api, again) {
  if (!asked && ids.some((id) => !names.has(id))) { asked = true; look(api).then(again, () => { asked = false; }); }
  return ids.map((id) => names.get(id) || (bin.version ? "(deleted)" : "…"));       // a listing has been seen and this id was not in it
}

/** -> the chosen ids in the order picked, or null when the window was closed. `multiple` false gives at most one. */
export async function pick(api, { title, kinds, multiple, current = [], hint = "", done: word = "Done", byName = false }) {
  asked = false;
  const found = (await look(api)).filter((m) => kinds.includes(m.kind));
  if (byName) found.sort((a, b) => String(a.name).localeCompare(String(b.name), undefined, { numeric: true }));          // clip 2 before clip 10: the order they were filmed in, as a rule
  if (!found.length) { c.toast.warn({ text: `Nothing to pick: the media bin has no ${kinds.join(" or ")} yet.` }); return null; }
  let chosen = multiple ? current.filter((id) => names.has(id)) : [], text = "";
  const thumb = (m) => (m.kind === "audio" ? undefined : `/fun/api/media/${encodeURIComponent(m.id)}/thumb`);
  const tiles = (list) => list.map((m) => ({ id: m.id, label: m.name, thumb: thumb(m), badge: m.kind, icon: m.kind === "audio" ? "audio" : undefined,
    ...(chosen.includes(m.id) ? { flags: [{ text: `✓ ${chosen.indexOf(m.id) + 1}`, title: "Picked, and its place in the order" }] } : {}) }));
  return new Promise((resolve) => {
    let done = false;
    const finish = (value) => { if (!done) { done = true; resolve(value); } };
    let win;
    const show = () => gallery.setItems(tiles(found.filter((m) => matchesText(m, text))));
    // Previews, as in the media bin itself: one click picks (single), clicks toggle and Done confirms (several).
    const gallery = c.gallery.adaptive({ id: "mediapick", items: tiles(found), selection: chosen, cols: 4, empty: "No file has all these words in its name, format or tags.",
      onActivate: (it) => {
        if (!multiple) { chosen = [it.id]; win.close("done"); return; }
        chosen = chosen.includes(it.id) ? chosen.filter((id) => id !== it.id) : [...chosen, it.id];
        gallery.setValue(chosen);
        show();
      } });
    const search = c.search.md({ label: "Search", placeholder: "Search by name, format or tag", onInput: (typed) => { text = typed; show(); } });
    win = c.modal.generic({ title, size: "lg", body: c.region.stack({ gap: "sm", children: [...(hint ? [c.hint.default({ text: hint })] : []), search, gallery] }), closeOnOutside: !multiple, onClose: (why) => finish(why === "done" ? chosen : null) });
    if (multiple) win.setFooter({ actions: [c.button.sm({ label: word, tone: "primary", onClick: () => win.close("done") })] });
  });
}
