// The menubar: File, Edit, View, Help.
import { composer as c } from "../../composer/composer.js";
import { list, remove } from "../../shell/project.js";
import { clipById, clipsOf, removeClips, swapPlaces } from "../../shell/clips.js";
import { shownScene, shownVideo } from "../../shell/selection.js";
import * as edits from "../../shell/edits.js";

const size = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`);

export default {
  id: "menus",
  mount: "menubar.menus",
  needs: ["project", "selection", "dom"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const ask = (title, value, confirmLabel) => c.modal.prompt({ title, label: "Name", value, confirmLabel }).result;
    const move = (by) => p.edit((pr) => swapPlaces(pr, sel.clip, by));

    // A file is chosen in a small window with a drop zone: the kit's own picker, no hidden input of ours.
    const choose = (title, hint, accept, multiple, onFiles) => {
      const win = c.modal.generic({ title, size: "sm", body: c.dropzone.default({ label: "Drop or choose a file", hint, accept, multiple,
        onFiles: async (files) => { win.close("done"); try { await onFiles(files); } catch (err) { c.toast.warn({ text: err.message }); } } }) });
    };
    const onTrack = () => Boolean(app.timelineSelection && (app.timelineSelection.audio || app.timelineSelection.overlay));       // a lane is picked, so no clip is shown as picked
    const actions = {
      save: async () => {
        await p.flush();
        const open = p.project, about = await app.api.projectVideos(open.id).catch(() => null);          // no answer: the settings can be saved all the same
        const which = await c.modal.choice({ title: "Save project file", subtitle: "Both can be opened with File ▸ Load Project File.", items: [
          { id: "settings", label: "Only settings", hint: "A small file: scenes, timeline, pipeline and prompts. Videos and pictures stay on this computer." },
          { id: "both", label: "Settings and videos", disabled: !(about && about.files), hint: about && about.files ? `A second file (${size(about.size)}) with the videos of the timeline, and the pictures and sounds this project uses. For another computer.` : "This project has no videos or pictures yet." },
        ] }).result;
        if (!which || p.project !== open) return;
        app.dom.saveBlob(new Blob([JSON.stringify(open, null, 2)], { type: "application/json" }), `${open.name || "project"}.json`);
        if (which === "both") app.dom.download(app.api.projectVideosUrl(open.id), "");
        if (which === "both" && about.missing) c.toast.warn({ text: `${about.missing === 1 ? "One file" : `${about.missing} files`} of the timeline ${about.missing === 1 ? "is" : "are"} no longer on this computer, so the videos file does not have ${about.missing === 1 ? "it" : "them"}.` });
      },
      load: () => choose("Load project file", "the project .json, its .videos.zip, or both together", ".json,.zip,application/json,application/zip", true, async (files) => {
        const zips = files.filter((f) => /\.zip$/i.test(f.name)), docs = files.filter((f) => !zips.includes(f));
        if (zips.length > 1 || docs.length > 1) throw new Error("Choose one project at a time: its .json, its .videos.zip, or both.");
        let data = null;
        if (docs.length) { try { data = JSON.parse(await docs[0].text()); } catch { throw new Error("That is not a project file."); } }
        if (zips.length) {
          const wait = c.notice.post({ id: "videos-in", tone: "info", title: "Bringing in the videos…", text: "The project opens when they are here." });
          let got; try { got = await app.api.importProjectVideos(zips[0], Boolean(data)); } finally { wait.remove(); }
          data = data || got.project;
          app.say("media");
        }
        await p.importProject(data, (text) => c.toast.warn({ text }));
      }),
      import: () => choose("Import media", "images, clips, audio", undefined, true, async (files) => {
        const r = await app.api.uploadMedia(files);
        (r.problems || []).forEach((text) => c.toast.warn({ text }));
        app.say("media");
      }),
      new: async () => { const name = await ask("New project", "Untitled"); if (name) await p.newProject(name.trim() || "Untitled"); },
      delete: async () => {
        const open = p.project;
        if (!(await c.modal.dialogue({ title: "Delete project", message: `Delete "${open.name}" for good?${app.runner?.holds?.(open.id) ? " It is generating right now: that is stopped too." : ""}`, tone: "danger", confirmLabel: "Delete" }).result)) return;
        if (app.runner?.holds?.(open.id)) app.runner.stop();
        await p.flush();
        const next = (await list()).find((r) => r.id !== open.id);     // asked before deleting, so a failure leaves the project alone
        if (!p.gone) await remove(open.id);
        if (app.toWindows) app.toWindows(open.id);
        if (p.project === open) p.dropEdits();
        if (next) await p.open(next.id); else await p.newProject("Untitled");
      },
      stopBackend: async () => {
        const ok = await c.modal.dialogue({ title: "Stop backend", tone: "danger", confirmLabel: "Stop",
          message: "Shut the backend down? Generating stops until it is started again (funui-backend, or open FunUI again). Projects and media stay. Results this computer has already are deleted on the backend." }).result;
        if (!ok) return;
        const done = () => c.toast.info({ text: "The backend is stopped. Settings ▸ Backend connects one again." });
        try { await app.api.backendStop(false); return done(); }
        catch (err) {
          if (!(err.body && err.body.busy)) return c.toast.warn({ text: err.message });
          const drop = await c.modal.dialogue({ title: "Jobs are still going", tone: "danger", confirmLabel: "Drop them and stop",
            message: `${err.message} Dropping them loses those runs.` }).result;
          if (!drop) return;
          try { await app.api.backendStop(true); done(); } catch (again) { c.toast.warn({ text: again.message }); }
        }
      },
      quit: async () => {
        const phase = app.generate && app.generate.state && app.generate.state().phase, going = phase === "queued" || phase === "running";
        const training = await app.api.trainRun(1e9).then((r) => r.state === "training", () => false);
        if (!(await c.modal.dialogue({ title: "Quit FunUI", confirmLabel: "Quit",
          message: "Close FunUI? Your project is saved first. A backend FunUI started itself stops with it; one that was already running keeps running."
            + (going ? " A run is still going: it is lost if FunUI started the backend." : "")
            + (training ? " A LoRA training is going on: if FunUI started the backend, it is paused first and can be carried on later." : "") }).result)) return;
        await p.flush();
        if (p.unsaved && !(await c.modal.dialogue({ title: "Not saved", tone: "danger", confirmLabel: "Quit without saving",
          message: "The project could not be saved. Quitting now loses the changes since the last save." }).result)) return;
        const r = await app.api.quit();
        c.overlay.blocking({ message: r && r.backend_stays
          ? "FunUI is closed. The backend keeps running. You can close this tab; type funui in a terminal to open it again."
          : "FunUI is closed. You can close this tab; type funui in a terminal to open it again." });
      },
      undo: () => p.undo(), redo: () => p.redo(),
      add: () => { const sc = p.edit((pr) => edits.addScene(pr)); if (sc) sel.pick(sc.id); },
      del: () => { const ids = [...sel.ids], videos = sel.clips; if (videos.length) p.edit((pr) => removeClips(pr, videos)); else p.edit((pr) => ids.map((id) => edits.removeScene(pr, id)).some(Boolean)); },
      left: () => move(-1), right: () => move(1),
      refresh: () => app.say("preview.refresh"),
      wizard: () => app.say("wizard.open"),
      tour: () => app.say("tour.start"), faq: () => app.say("tour.faq"), exit: () => app.say("tour.stop"),
      reset: () => app.resetLayout(),
      welcome: () => app.say("welcome.open"),
      exclude: () => {                       // all that are picked, as Delete: left out while one of them is still in, else taken back
        if (onTrack()) return;
        const of = (pr) => (sel.clips.length ? sel.clips.map((id) => clipById(pr, id)) : pr.scenes.filter((s) => sel.ids.includes(s.id)));
        const out = of(p.project).some((x) => !x.excluded);
        p.edit((pr) => { const all = of(pr); all.forEach((x) => { x.excluded = out; }); return all.length > 0; });
      },
    };
    const menus = {
      // Opens at once: what has to be asked for (the project list, whether a backend is connected) turns until its answer is there.
      File: (update) => {
        let recent = null, live = null;
        const rows = () => [{ id: "new", label: "New Project" }, ...(app.has.has("wizard") ? [{ id: "wizard", label: "Project Setup Wizard…" }] : []), { separator: true },
          { heading: "Open recent" }, ...(!recent ? [{ id: "-", label: "Reading the list…", busy: true }] : recent.length ? recent.slice(0, 8).map((r) => ({ id: `open:${r.id}`, label: r.name })) : [{ id: "-", label: "No projects", disabled: true }]),
          { separator: true }, { id: "save", label: "Save Project File…", hint: "Download", disabled: !p.project }, { id: "load", label: "Load Project File…" }, { separator: true }, { id: "import", label: "Import Media…" },
          { id: "delete", label: "Delete Current Project", danger: true, disabled: !p.project },
          { separator: true }, { id: "stopBackend", label: "Stop Backend", disabled: live === false, busy: live === null }, { id: "quit", label: "Quit FunUI" }];
        Promise.resolve().then(() => list()).catch(() => []).then((found) => { recent = found; update(rows()); });
        Promise.resolve().then(() => app.api.backend()).then((b) => b.phase === "connected").catch(() => false).then((found) => { live = found; update(rows()); });
        return rows();
      },
      Edit: () => { const video = shownVideo(app), order = clipsOf(p.project), at = video ? order.indexOf(video) : -1, none = video ? undefined : "Pick a video on Video 1 first.";
        const one = sel.clips.length ? "Video" : "Scene", n = (sel.clips.length || sel.ids.length), nothing = onTrack() || !(video || shownScene(app)) ? "Pick a scene or a video on the timeline first." : undefined, count = n > 1 ? `${n} ${one}s` : one; return [{ id: "undo", label: "Undo", hint: app.dom.mac ? "⌘Z" : "Ctrl+Z", disabled: !p.canUndo }, { id: "redo", label: "Redo", hint: app.dom.mac ? "⇧⌘Z" : "Ctrl+Shift+Z", disabled: !p.canRedo }, { separator: true },
        { id: "add", label: "Add Scene", disabled: !p.project }, { id: "del", label: `Delete ${count}`, disabled: Boolean(nothing), title: nothing }, { separator: true },
        { id: "left", label: "Move Video Left", hint: "earlier", disabled: at < 1, title: none || (at < 1 ? "It is the first video already." : undefined) }, { id: "right", label: "Move Video Right", hint: "later", disabled: at < 0 || at === order.length - 1, title: none || (at === order.length - 1 ? "It is the last video already." : undefined) }, { separator: true },
        { id: "exclude", label: n > 1 ? `Toggle Exclude of ${count}` : "Toggle Exclude", disabled: Boolean(nothing), title: nothing || (one === "Video" ? "Render leaves this video out" : "Generate leaves this scene out") }]; },
      View: () => [{ id: "refresh", label: "Refresh Preview" }, { id: "reset", label: "Reset Layout" }],
      Help: () => {
        const running = app.has.has("tour.running");
        return [...(app.has.has("tour") ? [{ id: "tour", label: running ? "Restart tour" : "Start tour" }, { id: "faq", label: "Skip to FAQ" },
          ...(running ? [{ id: "exit", label: "Exit tour" }] : []), { separator: true }] : []), { id: "welcome", label: "Welcome window…" }];
      },
    };
    const off = app.on((what) => { if (what === "project.load") actions.load(); });
    const pick = (id) => (id.startsWith("open:") ? p.open(id.slice(5)) : actions[id] && actions[id]());
    // A second click on the same menu closes it. Its own button counts as "inside" the open menu for outside-click
    // dismissal, so without this the click opened a second menu on top of the first.
    for (const [label, items] of Object.entries(menus)) {
      let menu = null;
      const button = c.button.menu({ label, tone: "ghost", onClick: () => {
        if (menu) return menu.close("toggle");
        const handle = c.menu.dropdown({ anchor: button, items: items((next) => { if (menu === handle) handle.setItems(next); }), onClose: () => { if (menu === handle) menu = null; },
          onPick: (id) => Promise.resolve(pick(id)).catch((err) => c.toast.warn({ text: err.message })) });
        menu = handle;
      } });
      host.append(button.node);
    }
    return off;
  },
};
