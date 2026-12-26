// What a right-click on a file in the bin offers.
import { composer as c } from "../../composer/composer.js";
import { FOR_ALL, referenceForAll, useForAll, withGuides } from "../../shell/edits.js";
import { MAX_GUIDES, effFps, effFrames } from "../../shell/scenes.js";
import { MAX_REFERENCES, sceneReferences } from "../../shell/reference_wiring.js";
import { modelRate, takesReferences } from "../../shell/frame_grid.js";
import { allTags } from "./find.js";

const PICTURES = [["first_frame", "First frame"], ["last_frame", "Last frame"], ["source_image", "Aspect ratio source"]];
const guided = (sc, id) => Boolean(sc) && (sc.guide_frames || []).some((g) => g.media === id);
const MAX_TAG = 40, MAX_TAGS = 32;       // as core/media.py keeps them
const scenes = (n) => `${n} scene${n === 1 ? "" : "s"}`;

/**
 * bin = { app, items(), picked(), slotOf(id), say(text), warn(text), redraw() }
 * -> { useAs(item), pin(item), tags(ids), run: { id: (item) => ... } }: rows for the menu, and what each of them does.
 */
export function mediaMenu({ app, items, picked, slotOf, say, warn, redraw, refresh, showTags }) {
  const p = app.project, project = () => p.project || {};
  const takes = (at) => (app.pipeline && app.pipeline.slots ? app.pipeline.slots() || [] : []).some((s) => (s.roles || []).some((r) => r.at === at));

  const takesRefs = () => { const all = (app.pipeline && app.pipeline.slots && app.pipeline.slots()) || []; return !all.length || takesReferences(all); };        // no pipeline read yet: not judged

  function useAs(item) {
    const sc = picked(), slot = slotOf(item.id), own = Boolean(sc && (sc.references || []).includes(item.id)), noScene = sc ? "" : "Select a scene first.";
    const everywhere = (project().every_references || []).includes(item.id), noRefs = takesRefs() ? "" : "The current model takes no references.";
    const row = (id, label, checked, why = "") => ({ id, label, checked, disabled: Boolean(why), title: why || undefined });
    return [
      row("ref", "Reference (selected scene)", own || Boolean(slot), noScene || (!own && slot ? "It is pinned for every scene: unpin it first." : own ? "" : noRefs)),
      row("refall", "Reference (all scenes)", everywhere, everywhere ? "" : noRefs),
      ...PICTURES.flatMap(([key, label]) => {
        const why = item.kind !== "image" && !(key === "source_image" && item.kind === "video") ? key === "source_image" ? "A sound has no shape." : "Only a picture can be used as this." : key !== "source_image" && !takes(`assets.${key}`) ? `The current model takes no ${label.toLowerCase()}.` : "";
        const one = Boolean(sc && sc[key] === item.id), all = project()[FOR_ALL[key]] === item.id;
        // What is on can always be taken off, also when the model has changed since.
        return [row(key, `${label} (selected scene)`, one, noScene || (one ? "" : why)), row(`${key}:all`, `${label} (all scenes)`, all, all ? "" : why)];
      }),
      row("guide", "Guide frame (selected scene)", guided(sc, item.id), noScene || (guided(sc, item.id) ? "" : item.kind !== "image" ? "Only a picture can be used as this." : !takes("assets.guide_1") ? "The current model takes no guide frames."
        : ((sc || {}).guide_frames || []).length >= MAX_GUIDES ? `A clip takes up to ${MAX_GUIDES} guide frames.` : "")),
    ];
  }

  const run = {
    guide: (item) => {
      const sc = picked(), have = sc.guide_frames || [], on = !guided(sc, item.id), rate = modelRate(app.pipeline.slots()) || effFps(sc, project());
      const next = on ? withGuides(have, [item.id], effFrames(sc, project()) / rate) : have.filter((g) => g.media !== item.id);
      p.setScene(p.selected.id, "guide_frames", next);
      if (on) say("Guide frame added in the middle of the clip. Set its time in the Scene tab, under Pictures.");
      redraw();
    },
    ref: (item) => {
      const have = picked().references || [];
      p.setScene(p.selected.id, "references", have.includes(item.id) ? have.filter((r) => r !== item.id) : [...have, item.id]);
    },
    refall: (item) => {
      let r = null;
      p.edit((pr) => {
        const plan = (s) => sceneReferences(s, pr.fixed_references).ids;
        r = referenceForAll(pr, item.id, { has: (s) => plan(s).includes(item.id), room: (s) => plan(s).length < MAX_REFERENCES });
        return true;
      });
      if (!r) return;
      say(r.on ? `Added as a reference to ${scenes(r.n)}.${r.have ? ` ${r.have} already had it.` : ""}${r.full ? ` ${r.full} had no free reference slot.` : ""} New scenes get it too.`
        : `No longer a reference in ${scenes(r.n)}. New scenes start without it.`);
      redraw();
    },
    // Pinned at the number it holds now, for every scene; or the pin taken off.
    pin: (item) => {
      const s = slotOf(item.id);
      if (s) p.edit((pr) => { const next = { ...(pr.fixed_references || {}) }; if (s.pinned) delete next[item.id]; else next[item.id] = s.n; pr.fixed_references = next; return true; });
    },
    addTag: (item) => addTag([item.id]),
    sameTags: (item) => showTags(item.tags || []),
  };
  for (const [key, label] of PICTURES) {
    run[key] = (item) => { p.setScene(p.selected.id, key, picked()[key] === item.id ? (key === "source_image" ? "" : null) : item.id); redraw(); };
    run[`${key}:all`] = (item) => {
      let r = null;
      p.edit((pr) => { r = useForAll(pr, key, item.id); return true; });
      if (!r) return;
      say(r.on ? `${label} of every scene now (${scenes(r.n)} changed). New scenes start with it.` : `Taken off ${scenes(r.n)}.${r.back ? ` ${r.back} ${r.back === 1 ? "has its" : "have their"} own picture back.` : ""} New scenes start without it.`);
      redraw();
    };
  }

  const pin = (item) => { const s = slotOf(item.id); return s && s.n <= 16 ? [{ id: "pin", label: `Pin this reference to slot R${s.ord}`, checked: s.pinned, title: "The same picture keeps this place in every scene. The numbers in a prompt count without gaps: with nothing before it, it is Picture 1." }] : []; };

  async function save(changes) {
    try { for (const [id, tags] of changes) await app.api.setMediaTags(id, tags); } catch (err) { warn(`The tags were not saved: ${err.message}`); }
    await refresh();
  }
  const tagsOf = (id) => (items().find((m) => m.id === id) || {}).tags || [];
  /** A small window for new tags; the ones other files have are offered while typing. `ids`: every file that gets them. */
  function addTag(ids) {
    const have = ids.map(tagsOf), others = allTags(items()).filter((t) => !have.every((l) => l.includes(t)));
    const editor = c.tags.editor({ label: "New tags", placeholder: "Type a tag", suggestions: others, maxChars: MAX_TAG });
    // A tag other files have is written the way they have it: "Dog" and "dog" would never be found together.
    const known = (t) => allTags(items()).find((x) => x.toLowerCase() === t.toLowerCase()) || t;
    const add = () => {
      const fresh = editor.flush().map(known), next = ids.map((id) => [id, [...new Set([...tagsOf(id), ...fresh])]]);
      win.close("done");
      if (next.some(([, list]) => list.length > MAX_TAGS)) warn(`A file holds up to ${MAX_TAGS} tags: the ones after that were not added.`);
      if (fresh.length) save(next);
    };
    const win = c.modal.generic({ title: ids.length > 1 ? `Add tags to ${ids.length} files` : "Add tag", size: "sm",
      body: c.region.stack({ gap: "sm", children: [c.field.default({ label: ids.length > 1 ? "Tags to add" : "New tags", hint: `Press Enter after each one. A tag has up to ${MAX_TAG} characters.`, control: editor }), ...(others.length ? [c.label.section({ text: "Used on other files" }), c.tags.cloud({ label: "Used on other files", items: others.map((tag) => ({ tag, count: items().filter((m) => (m.tags || []).includes(tag)).length })), onPick: (tag) => editor.add(tag) })] : [])] }),
      actions: [c.button.md({ label: "Cancel", tone: "ghost", onClick: () => win.close("cancelled") }), c.button.md({ label: "Add", tone: "primary", onClick: add })] });
    editor.focus();
  }

  /** `ids`: the files picked together, whose tags are taken off together. */
  const tags = (item, ids = [item.id]) => {
    const list = ids.length > 1 ? allTags(items().filter((m) => ids.includes(m.id))) : item.tags || [];
    return [
      { id: "addTag", label: "Add tag…" },
      { label: ids.length > 1 ? `Remove tag from ${ids.length} files` : "Remove tag", disabled: !list.length, items: list.map((t) => ({ id: `untag:${t}`, label: t })) },
      { id: "sameTags", label: "Show only media with same tags", disabled: !(item.tags || []).length, title: (item.tags || []).length ? undefined : "This file has no tags." },
      { text: `Tags: ${list.length ? list.join(", ") : "none"}` },
    ];
  };

  /** Does what the row with this id says. -> whether it knew the id. */
  function pick(id, item, ids = [item.id]) {
    if (run[id]) { run[id](item); return true; }
    if (id.startsWith("untag:")) { const tag = id.slice(6); save((ids.length > 1 ? ids : [item.id]).map((x) => [x, x === item.id ? item.tags || [] : tagsOf(x)]).filter(([, l]) => l.includes(tag)).map(([x, l]) => [x, l.filter((t) => t !== tag)])); return true; }
    return false;
  }
  return { useAs, pin, tags, pick, addTag };
}
