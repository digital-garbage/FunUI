// The media bin: files brought in (reference images, clips), kept apart from what runs produce.
import { shownClip } from "../../shell/selection.js";
import { composer as c } from "../../composer/composer.js";
import { learn } from "../../shell/bin.js";
import { referenceNumbers, sceneReferences } from "../../shell/reference_wiring.js";
import { MEDIA_DRAG } from "../../shell/dnd.js";
import { allReferences, clearReferences, dropMedia } from "../../shell/edits.js";
import { firstScene, ownerOf } from "../../shell/scenes.js";
import { allTags, hasTags, matchesText, searchButton, tagFilter } from "./find.js";
import { mediaMenu } from "./menu.js";

const base = (id) => `/fun/api/media/${encodeURIComponent(id)}`;

export default {
  id: "media",
  mount: "assets.media",
  needs: ["project", "api", "dom"],
  setup({ host, app }) {
    const p = app.project, api = app.api;
    let items = [];
    const tell = (text) => c.toast.warn({ text });

    const SELECT = "Select: click files or pull a rectangle over them, then tag or delete them together";
    const toggle = (id) => { if (chosen.has(id)) chosen.delete(id); else chosen.add(id); draw(true); };
    const FILTERS = [{ value: "all", label: "All" }, { value: "video", icon: "film", title: "Video" }, { value: "audio", icon: "audio", title: "Audio" }, { value: "image", icon: "image", title: "Images" }];
    const SORTS = [{ value: "name", label: "Name A-Z" }, { value: "name-", label: "Name Z-A" }, { value: "kind", label: "Type" }, { value: "added", label: "Date added" }];
    const VIEWS = [{ value: "adaptive", label: "Grid" }, { value: "list", label: "List" }, { value: "icons", label: "Icons" }];
    const DENSITY = [{ value: "0", label: "Auto" }, ...[1, 2, 3, 4].map((n) => ({ value: String(n), label: `${n}×` }))];
    // Finished work is newest first: its names are codes. What was brought in goes by name.
    const show = { tab: "media", filter: "all", sort: "name", sortExports: "added", view: "adaptive", cols: "0" };
    const find = { text: "", tags: new Set() };
    const sortKey = () => (show.tab === "exports" ? "sortExports" : "sort");
    // How the bin is laid out is remembered with the project (a rental's browser starts empty), checked against what is offered.
    // The project may open after the bin does, so it is read whenever a different project shows up, not once at setup.
    const KEPT = { sort: SORTS, sortExports: SORTS, view: VIEWS, cols: DENSITY };
    let adopted = null;
    const remember = () => { if (p.setPref) p.setPref("media_show", { sort: show.sort, sortExports: show.sortExports, view: show.view, cols: show.cols }); };

    let selecting = false;
    const chosen = new Set();
    const peek = (it) => { const item = items.find((m) => m.id === it.id); if (!item) return; app.mediaPeek.item = item; app.say("media.peek"); };       // a click looks at it on the monitor
    const picked = () => { const s = !app.selection || shownClip(app) ? p.selected : p.project && firstScene(p.project); return s && ownerOf(p.project, s); };       // the clip picked on the timeline, else Scene 1; a cut's pictures are the whole uncut scene's
    const inform = (text) => c.toast.info({ text });
    /** The slot number this picture holds in the selected scene, and whether it is pinned there: null when it is not one of its references. */
    const slotOf = (id) => {
      const sc = picked();
      if (!sc) return null;
      const plan = sceneReferences(sc, (p.project || {}).fixed_references), i = plan.ids.indexOf(id);
      if (i < 0) return null;
      const nums = referenceNumbers(plan.ids, plan.pins), kindOf = (x) => (items.find((m) => m.id === x) || {}).kind;
      return { n: nums[i], ord: plan.ids.filter((r, j) => nums[j] <= nums[i] && kindOf(r) === kindOf(id)).length, pinned: id in plan.pins };       // ord: the number the tile shows (per kind)
    };
    const itemOf = (it) => items.find((m) => m.id === it.id) || it;
    const menu = mediaMenu({ app, items: () => items, picked, slotOf, say: inform, warn: tell, redraw: () => draw(true), refresh: () => refresh(),
      showTags: (tags) => { find.tags = new Set(tags); draw(true); } });
    const extras = (it) => (app.mediaMenu || []).flatMap((f) => { try { return f(it, items.find((m) => m.id === it.id)) || []; } catch { return []; } });       // entries other features add to a tile's menu: { id, label, run }
    const context = (it, e) => {
      const item = itemOf(it), more = extras(it);
      // Files picked in Select mode get their tags together.
      const many = selecting && chosen.has(it.id) && chosen.size > 1, ids = many ? [...chosen] : [it.id];
      c.menu.context({ x: e.clientX, y: e.clientY,
        onPick: (id) => { if (many && id === "addTag") return menu.addTag(ids); if (many && id === "delete") return removeMany(); if (act[id]) return act[id](it); if (!menu.pick(id, item, ids)) more.find((x) => x.id === id)?.run(); },
        items: [{ id: "look", label: (app.mediaPeek || {}).shown === it.id ? "Close preview" : "Preview" }, { label: "Use as", items: menu.useAs(item) }, ...menu.pin(item),
          { label: "Tags", items: menu.tags(item, ids) }, { id: "rename", label: "Rename…" }, { id: "export", label: "Save to your computer" },
          ...more.map(({ id, label, disabled }) => ({ id, label, disabled })), { separator: true }, { id: "delete", label: many ? `Delete ${ids.length} files from the bin` : "Delete from the bin", danger: true }] });
    };
    /** What the dialog adds when clips, sounds or pictures on this project's timeline play from these files. */
    const onTimeline = (ids) => {
      const pr = p.project || {}, dead = new Set(ids), from = ids.length === 1 ? "it" : "them";
      const clips = (pr.scenes || []).filter((sc) => dead.has((sc.source || {}).media_ref)).length;
      const rest = [...(pr.audio_tracks || []), ...(pr.overlay_tracks || [])].filter((x) => dead.has(x.media_ref) || dead.has(x.pinned_bin_ref)).length;
      const say = (n, one, many, then) => (n ? ` ${n === 1 ? `One ${one} on this project's timeline plays` : `${n} ${many} on this project's timeline play`} from ${from}: ${then(n === 1)}` : "");
      return say(clips, "clip", "clips", (one) => `Render stops there until you remove or replace ${one ? "it" : "them"}.`)
        + say(rest, "sound or picture", "sounds or pictures", (one) => `Render leaves ${one ? "it" : "them"} out and says so.`);
    };
    /** Delete these from the bin, and nothing in this project may keep pointing at them. */
    async function gone(ids) {
      const dead = new Set();
      try {
        for (const id of ids) { await api.deleteMedia(id); dead.add(id); }
      } catch (err) { tell(`${err.message}${dead.size ? ` (${dead.size} of ${ids.length} were deleted)` : ""}`); }
      try {
        p.addMade((pr) => dropMedia(pr, (id) => dead.has(id)));          // no step of Undo: the files cannot come back
        ids.forEach((id) => chosen.delete(id));
      } catch (err) { tell(err.message); }
      await refresh();
    }
    const act = {
      look: (it) => peek(it),
      rename: async (it) => {
        const name = await c.modal.prompt({ title: "Rename media", label: "Name", value: (items.find((m) => m.id === it.id) || {}).name || "", confirmLabel: "Rename" }).result;
        if (!name || !name.trim()) return;
        try { await api.renameMedia(it.id, name.trim()); await refresh(); } catch (err) { tell(err.message); }
      },
      export: (it) => { const m = items.find((x) => x.id === it.id); app.dom.download(`${base(it.id)}/file`, m ? m.name : it.id); },
      delete: async (it) => {
        const name = (items.find((m) => m.id === it.id) || {}).name || "this file";
        if (!(await c.modal.dialogue({ title: "Delete media", message: `Delete “${name}” from the bin for good? Scenes in other projects that use it will lose it too.${onTimeline([it.id])}`, tone: "danger", confirmLabel: "Delete" }).result)) return;
        await gone([it.id]);
      },
    };
    const props = { id: "media", items: [], empty: "No media yet. Drop images or clips here.", onActivate: (it) => (it.pinned ? drop.pick() : selecting ? toggle(it.id) : peek(it)), onContext: context, drag: { type: MEDIA_DRAG, data: (it) => ({ id: it.id, kind: (items.find((m) => m.id === it.id) || {}).kind }) } };
    const galleries = { adaptive: c.gallery.adaptive(props), list: c.gallery.list(props), icons: c.gallery.icons(props) };
    const shelf = c.region.stack({ gap: "none", children: [galleries.adaptive] });
    const note = c.text.sm({ text: "" });
    note.node.hidden = true;                // an empty line would still take its gap in the bar
    const sending = c.text.sm({ text: "" });
    sending.node.hidden = true;          // how far the files are on their way to the backend
    const drop = c.dropzone.tile({ label: "Add files: choose them or drop them here (images, clips, audio)",
      onFiles: async (files) => {
        try { const r = await api.uploadMedia(files, (i, n, name, f) => { note.node.hidden = false; note.setText(`Uploading ${i + 1}/${n}: ${name}${f ? ` ${f >= 1 ? "(saving...)" : `${Math.round(f * 100)}%`}` : ""}`); }); (r.problems || []).forEach(tell); if (show.tab !== "media") { show.tab = "media"; tabs.setValue("media"); } await refresh(); } catch (err) { tell(err.message); }
        note.setText(""); note.node.hidden = true;
      } });
    const seg = (label, options, key) => c.segmented.sm({ label, options, value: show[key], onChange: (v) => { show[key] = v; remember(); draw(true); } });
    const filter = seg("Show", FILTERS, "filter");
    const tabs = c.segmented.sm({ label: "Media bin", options: [{ value: "media", label: "Media", title: "What you brought in" }, { value: "exports", label: "Exports", title: "Finished renders, sounds and clips saved from the timeline. They stay until you delete them." }],
      value: show.tab, onChange: (v) => { show.tab = v; sort.setValue(show[sortKey()]); chosen.clear(); draw(true); } });
    const search = searchButton(find, () => draw(true));
    const tagRow = tagFilter(find, () => allTags(items), () => draw(true));
    const tileSize = seg("Tile size", DENSITY, "cols"), view = seg("View", VIEWS, "view");       // only the grid has columns
    const sizeRow = c.settingsRow.default({ label: "Tile size", control: tileSize });
    const sort = c.select.sm({ label: "Sort", options: SORTS, value: show.sort, onChange: (v) => { show[sortKey()] = v; remember(); draw(true); } });
    const selectBtn = c.button.md({ icon: "checkSquare", label: "", tone: "ghost", title: SELECT, onClick: () => { selecting = !selecting; chosen.clear(); draw(true); } });
    let shownIds = [];                // the files on screen now: what Select all takes
    const all = c.button.sm({ label: "Select all", tone: "ghost", title: "Pick every file shown here. Files hidden by the tab, the type, the search or the tags are left out.", onClick: () => { shownIds.forEach((id) => chosen.add(id)); draw(true); } });
    const none = c.button.sm({ label: "Deselect all", tone: "ghost", title: "Pick nothing, and stay in Select mode", onClick: () => { chosen.clear(); draw(true); } });
    const bulk = c.button.sm({ icon: "trash", label: "0", title: "Delete the picked files", tone: "danger", onClick: () => removeMany() });
    async function removeMany() {
      const ids = [...chosen];
      if (!ids.length || !(await c.modal.dialogue({ title: "Delete media", message: `Delete ${ids.length} file${ids.length > 1 ? "s" : ""} from the bin for good? Scenes in other projects that use them will lose them too.${onTimeline(ids)}`, tone: "danger", confirmLabel: "Delete" }).result)) return;
      await gone(ids);
      selecting = false; chosen.clear(); draw(true);       // Delete ends Select mode
    }
    const controls = { sort, view: view, cols: tileSize };
    // Sort, view and tile size share one pop-up behind a button, so the bin keeps its height for the files.
    let looksPop = null;
    const looks = c.button.md({ icon: "sliders", label: "", title: "Sort and view", tone: "ghost", pressed: false, onClick: () => {
      if (looksPop) return looksPop.close();
      looksPop = c.popover.anchored({ anchor: looks, side: "bottom", align: "end", onClose: () => { looksPop = null; },
        narrow: true, body: c.inset.group({ rows: [c.settingsRow.default({ label: "Sort", control: sort }), c.settingsRow.default({ label: "View", control: view }), sizeRow, tagRow.row] }) });
      looksPop.reposition();
    } });
    let connected = false;
    const syncBtn = c.button.md({ icon: "refresh", label: "", tone: "ghost", title: "Send every file the backend does not have, and look again at what could not be sent", disabled: true,
      onClick: async () => { syncBtn.setBusy(true); try { await api.mediaSyncRun(); } catch (err) { tell(err.message); } await where(); draw(true); } });
    const clearRefs = c.button.md({ icon: "eraser", label: "", tone: "ghost", title: "Clear references: stop using every reference picture in every scene (pinned ones stay)", onClick: () => p.edit(clearReferences) });
    const pickBar = c.toolbar.default({ items: [all, none], trailing: [bulk] });       // only in Select mode
    const bar = c.region.stack({ gap: "sm", sticky: true, children: [c.toolbar.default({ grow: true, items: [tabs], trailing: [clearRefs, syncBtn, selectBtn] }), pickBar, note, sending, c.toolbar.default({ grow: true, items: [filter], trailing: [search, looks] })] });
    const nothing = c.hint.default({ text: "" });
    nothing.node.hidden = true;
    host.append(bar.node, nothing.node, shelf.node);
    drop.node.hidden = true; host.append(drop.node);           // only its file chooser and drop handling are used: the "＋ Add files" tile in the bin opens the chooser
    drop.dropOn(shelf.node);          // dropped files are taken anywhere on the bin, not only on the small card

    let drawn = "";
    function adopt() {
      const id = p.project ? p.project.id : null;
      if (!id || id === adopted) return false;
      adopted = id;
      const kept = p.pref ? p.pref("media_show", null) : null;
      if (kept && typeof kept === "object") for (const k in KEPT) if (KEPT[k].some((o) => o.value === kept[k])) { show[k] = kept[k]; if (controls[k]) controls[k].setValue(kept[k === "sort" ? sortKey() : k] || show[k]); }
      return true;
    }
    function draw(force) {
      if (adopt()) force = true;
      const sc = picked(), plan = sc ? sceneReferences(sc, (p.project || {}).fixed_references) : { ids: [], pins: {} }, refs = plan.ids, nums = referenceNumbers(refs, plan.pins);
      const key = `${allReferences(p.project || {}).size}|${["source_image", "first_frame", "last_frame"].map((k) => (sc || {})[k])}|${((sc || {}).guide_frames || []).map((g) => g.media)}|${refs}|${nums}|${JSON.stringify(plan.pins)}|${items.map((m) => m.id)}|${selecting}|${[...chosen]}|${show.filter}|${show.tab}|${find.text}|${[...find.tags]}`;
      if (!force && key === drawn) return;           // typing elsewhere must not rebuild the thumbnails
      drawn = key;
      const known = allTags(items);
      for (const t of [...find.tags]) if (!known.includes(t)) find.tags.delete(t);         // the last file with it is gone, or lost it
      tagRow.draw();
      looks.setPressed(find.tags.size > 0);
      const passes = (m) => (show.filter === "all" || m.kind === show.filter) && matchesText(m, find.text) && hasTags(m, find.tags);
      const here = (m) => Boolean(m.export) === (show.tab === "exports");
      const found = items.filter(passes), visible = new Set(found.filter(here).map((m) => m.id));
      for (const id of [...chosen]) if (!visible.has(id)) chosen.delete(id);       // a file out of sight is not picked
      const order = show[sortKey()], rev = order.endsWith("-") ? -1 : 1, by = order.replace("-", "");
      const shown = found.filter(here).sort((x, y) => rev * (by === "added" ? (y.added || 0) - (x.added || 0) : String(x[by === "kind" ? "kind" : "name"]).localeCompare(String(y[by === "kind" ? "kind" : "name"]))));
      const g = galleries[show.view];
      shelf.set([g]);
      if (g.setCols) g.setCols(Number(show.cols));
      sizeRow.node.hidden = !g.setCols;
      // Numbered per kind, as the model's inputs are: the first sound is R1 even when a picture holds the first slot.
      const kindOf = (id) => (items.find((m) => m.id === id) || {}).kind;
      const ordinal = (id) => { const i = refs.indexOf(id); return refs.filter((r, j) => nums[j] <= nums[i] && kindOf(r) === kindOf(id)).length; };
      // what the selected scene uses is marked on its tile, so a reference can be told from the rest
      const flags = (m) => [sc && sc.first_frame === m.id ? { text: "◧", title: "First frame of the selected scene" } : null,
        sc && sc.last_frame === m.id ? { text: "◨", title: "Last frame of the selected scene" } : null,
        sc && (sc.guide_frames || []).some((g) => g.media === m.id) ? { text: "▣", title: "Guide frame of the selected scene" } : null,
        sc && sc.source_image === m.id ? { text: "◐", title: "Aspect ratio source of the selected scene" } : null,
        refs.includes(m.id) ? { text: `R${ordinal(m.id)}${plan.pins[m.id] ? " •" : ""}`, title: `${m.kind === "image" ? "Reference" : m.kind[0].toUpperCase() + m.kind.slice(1) + " reference"} ${ordinal(m.id)} for the selected scene${plan.pins[m.id] ? ", pinned to every scene" : ""}` } : null].filter(Boolean);
      const narrowed = show.filter !== "all" || find.text || find.tags.size, elsewhere = found.length - shown.length;
      nothing.node.hidden = shown.length > 0 || (!narrowed && show.tab === "media");
      nothing.setText(narrowed ? `Nothing here matches.${elsewhere ? ` ${elsewhere} in ${show.tab === "exports" ? "Media" : "Exports"}.` : ""}` : "Finished renders, sounds and clips you save from the timeline are kept here until you delete them.");
      shelf.node.hidden = show.tab === "exports" && !shown.length;
      g.setItems([...(show.tab === "exports" ? [] : [{ id: "__add__", label: "Add files", icon: "plus", pinned: true }]), ...shown.map((m) => ({ id: m.id, label: m.name, thumb: m.kind === "audio" ? undefined : `${base(m.id)}/thumb`, icon: m.kind === "audio" ? "audio" : undefined, badge: m.kind, flags: flags(m), strip: strips[m.filename] }))]);
      g.setValue(selecting ? [...chosen] : sc ? [sc.first_frame, sc.last_frame, sc.source_image, ...(sc.guide_frames || []).map((g) => g.media), ...refs].filter(Boolean) : []);
      selectBtn.setPressed(selecting);
      selectBtn.node.title = selecting ? "Done selecting: leave Select mode" : SELECT;
      pickBar.node.hidden = !selecting;
      let before = [];               // a pull adds to what was picked before it
      for (const [name, x] of Object.entries(galleries)) x.setSweep(selecting && name === show.view ? { onStart: () => { before = [...chosen]; }, onSweep: (ids) => { chosen.clear(); [...before, ...ids].forEach((id) => chosen.add(id)); draw(true); } } : null);
      shownIds = shown.map((m) => m.id);
      all.setDisabled(!shownIds.length || chosen.size === shownIds.length);
      none.setDisabled(!chosen.size);
      bulk.setLabel(String(chosen.size));
      bulk.setDisabled(!chosen.size);
      const inUse = allReferences(p.project || {}).size;
      clearRefs.setDisabled(!inUse);
      clearRefs.node.title = inUse ? `Clear references: stop using every reference picture in every scene (${inUse} in use; pinned ones stay)` : "Clear references: no scene uses a reference picture";
    }
    let strips = {}, poll = null;                       // file name -> "local" | "both" | "server", as the line to the backend says (nothing when none is connected)
    async function where() {
      try {
        const a = api.mediaSync ? await api.mediaSync() : null, files = (a && a.files) || {};
        connected = Boolean(a && a.connected);
        // With no backend every file is only on this computer: yellow. Finished work stays here until a job asks for it, so it carries no mark.
        const next = Object.fromEntries(Object.entries(files).filter(([, f]) => !(f.where === "local" && (f.quiet || (connected && f.asked === false)))).map(([n, f]) => [n, f.where]));
        const left = Object.values(next).filter((w) => w === "local").length;
        const checking = (connected && a.progress && a.progress.checking) || 0;          // not known yet: said as a question, not as files to send
        const going = connected && Boolean((a.progress && a.progress.files) || checking);
        syncBtn.setBusy(going);
        syncBtn.setDisabled(!connected || !left);          // nothing to send: nothing to press
        syncBtn.node.title = "Sync: " + (!connected ? "no backend is connected, so every file is only on this computer" : checking ? "asking the backend which files it has" : going ? `sending ${left} file${left > 1 ? "s" : ""} to the backend`
          : left ? `${left} file${left > 1 ? "s" : ""} not on the backend yet: send them now` : "every file is on the backend");
        const changed = JSON.stringify(next) !== JSON.stringify(strips);
        strips = next;
        const pr = a && a.connected ? a.progress : null;
        sending.setText(pr && pr.files ? `Sending to the backend: ${pr.files} file${pr.files > 1 ? "s" : ""} left` +
          (pr.total ? `, ${Math.round(100 * (1 - pr.bytes / pr.total))}% of ${(pr.total / 1048576).toFixed(0)} MB` : "") + (pr.name ? ` (${pr.name})` : "") +
          (pr.failed ? `; ${pr.failed} could not be sent yet` : "") : "");
        sending.node.hidden = !(pr && pr.files);
        clearTimeout(poll);
        if (going || (connected && left)) poll = setTimeout(async () => { await where(); draw(true); }, 3000);       // files still going up
        return changed;
      } catch {          // the app did not answer: nothing is known, so nothing is claimed, and it is asked again
        strips = {}; connected = false; syncBtn.setBusy(false); syncBtn.setDisabled(true); sending.node.hidden = true;
        clearTimeout(poll); poll = setTimeout(async () => { await where(); draw(true); }, 10000);
        return false;
      }
    }
    async function refresh() {
      try {
        items = (await api.media()).media || []; learn(items); app.say("bin");
      } catch (err) { tell(err.message); }
      await where();
      draw(true);
    }
    refresh();
    // Another window, or another machine, may have added or deleted files meanwhile.
    const back = app.dom && app.dom.onWindow && app.dom.onWindow("focus", () => api.media().then((r) => { if (JSON.stringify(r.media || []) !== JSON.stringify(items)) refresh(); }).catch(() => {}));
    // "media": another feature put something in the bin. "backend": another one, or none, is connected now: what it holds is asked again.
    const off = app.on((what) => (what === "media" ? refresh() : what === "backend" ? where().then(() => draw(true)) : draw()));
    return () => { off(); if (back) back(); };
  },
};
