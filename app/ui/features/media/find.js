// Finding a file in the bin: by words (name, format, tag) and by the tags it must carry.
import { composer as c } from "../../composer/composer.js";

const wordsOf = (text) => String(text || "").toLowerCase().split(/\s+/).filter(Boolean);
export const formatOf = (m) => String(m.filename || m.name || "").split(".").pop().toLowerCase();

/** Whether every word is somewhere in the file's name, its format or one of its tags. */
export function matchesText(m, query) {
  const hay = [m.name, formatOf(m), ...(m.tags || [])].map((x) => String(x || "").toLowerCase());
  return wordsOf(query).every((w) => hay.some((h) => h.includes(w)));
}

/** Whether the file carries every one of these tags. */
export const hasTags = (m, tags) => [...tags].every((t) => (m.tags || []).includes(t));

/** Every tag in the bin, by name. */
export const allTags = (items) => [...new Set(items.flatMap((m) => m.tags || []))].sort((a, b) => a.localeCompare(b));

/** The search button and its small window: a field, Search and Clear. `find` = { text }, changed only by those two (and Enter). */
export function searchButton(find, onChange) {
  let pop = null;
  const button = c.button.md({ icon: "search", label: "", title: "Search the media bin", tone: "ghost", pressed: false, onClick: () => {
    if (pop) return pop.close();
    const field = c.input.md({ label: "Search", placeholder: "Name, format or tag", value: find.text });
    const set = (text) => { find.text = text.trim(); mark(); onChange(); };
    field.node.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); set(field.node.value); } });
    pop = c.popover.anchored({ anchor: button, side: "bottom", align: "end", narrow: true, onClose: () => { pop = null; }, body: c.region.stack({ gap: "sm", children: [
      field,
      c.hint.default({ text: "Shows files that have every word in their name, format (such as mp4 or png) or tags." }),
      c.toolbar.default({ items: [], trailing: [
        c.button.sm({ label: "Clear", tone: "ghost", title: "Empty the field and show every file again", onClick: () => { field.setValue(""); set(""); } }),
        c.button.sm({ label: "Search", tone: "primary", onClick: () => set(field.node.value) })] }),
    ] }) });
    field.node.focus();
  } });
  const mark = () => { button.setPressed(Boolean(find.text)); button.node.title = find.text ? `Search the media bin (now: ${find.text})` : "Search the media bin"; };
  return button;
}

/** The "Tags" row of the sort and view window: which tags a file must have, picked from a list, and an X that shows every file again.
 *  `find.tags` is the set; `tags()` says what there is to pick. */
export function tagFilter(find, tags, onChange) {
  const set = (list) => { find.tags = new Set(list); draw(); onChange(); };
  const open = () => c.popover.anchored({ anchor: pick, side: "bottom", align: "end",
    body: c.checklist.default({ label: "Tags a file must have", items: tags().map((t) => ({ value: t, label: t })), values: [...find.tags], onChange: set }) });
  const pick = c.button.sm({ label: "", tone: "neutral", onClick: open });
  const clear = c.iconButton.sm({ icon: "close", label: "Stop filtering by tags", onClick: () => set([]) });
  function draw() {
    const chosen = [...find.tags], any = tags().length > 0;
    pick.setLabel(chosen.length ? (chosen.length === 1 ? chosen[0].slice(0, 18) : `${chosen.length} tags`) + " ▾" : any ? "Any ▾" : "No tags yet");
    pick.setDisabled(!any);
    pick.node.title = chosen.length ? `Showing files with: ${chosen.join(", ")}` : any ? "Pick the tags a file must have" : "Add tags with a right-click on a file";
    clear.node.toggleAttribute("disabled", !chosen.length);
  }
  draw();
  const row = c.settingsRow.default({ label: "Tags", hint: "Only files that have all the chosen tags are shown.", control: c.toolbar.default({ items: [pick, clear] }) });
  return { row, draw };
}
