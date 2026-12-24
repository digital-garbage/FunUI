// "＋ From bin" on the timeline toolbar: a video from the media bin as a clip of its own, or a sound as an audio track at the playhead.
import { composer as c } from "../../composer/composer.js";
import { addVideoClip, addAudioTrack } from "../../shell/imports.js";
import { binFile } from "../../shell/binvideo.js";
import { learn } from "../../shell/bin.js";
import { onMediaDrop } from "../../shell/dnd.js";
import { addScene } from "../../shell/edits.js";
import { isVideoClip, isSubclip } from "../../shell/scenes.js";

export default {
  id: "imports",
  mount: "timeline.toolbar",
  needs: ["project", "api", "playhead", "dom"],
  setup({ host, app }) {
    const p = app.project;
    /** How long the file is; the app looks into a file this browser cannot read. null when nothing can tell. */
    const lengthOf = async (asset) => {
      const own = await app.dom.length(asset.kind, binFile(asset.id));
      if (own != null) return own;
      try { return (await app.api.mediaSeconds(asset.id)).seconds; } catch { return null; }
    };

    /** -> asks whether the project open now is still the one that was open when this was called: an answer that comes later belongs to that one alone. */
    const staying = () => { const id = p.project && p.project.id; return () => Boolean(p.project) && p.project.id === id; };

    async function choose(kind) {
      const here = staying();
      let bin;
      try { const all = (await app.api.media()).media || []; learn(all); bin = all.filter((m) => m.kind === kind); } catch (err) { return c.toast.warn({ text: `Could not read the media bin: ${err.message}` }); }
      if (!here()) return;
      const chosen = [], put = c.button.md({ label: "Add", tone: "primary", disabled: true, onClick: async () => { win.close("done"); for (const id of chosen) await add(bin.find((m) => m.id === id), here); } });
      const win = c.modal.generic({ title: kind === "video" ? "Add video clips" : "Add audio tracks", size: "sm", actions: bin.length ? [c.button.md({ label: "Cancel", tone: "ghost", onClick: () => win.close("cancelled") }), put] : undefined, body: c.region.stack({ gap: "sm", children: [
        c.hint.default({ text: kind === "video" ? "Pick one or more, in the order they should play. Video clips play as they are and are skipped by Generate." : "Pick one or more. Each gets a track of its own that starts at the playhead." }),
        bin.length ? c.checklist.default({ label: "Media", items: bin.map((m) => ({ value: m.id, label: m.name })), values: [], onChange: (v) => { chosen.splice(0, chosen.length, ...v); put.setDisabled(!chosen.length); } })
          : c.hint.default({ text: `The media bin has no ${kind} yet: drop one onto the Assets panel first.` })] }) });
    }

    async function add(asset, here = staying()) {
      const at = app.playhead.at, seconds = await lengthOf(asset);
      if (!here()) return;
      const made = p.edit((pr) => (asset.kind === "video" ? addVideoClip(pr, asset, seconds) : addAudioTrack(pr, asset, at, seconds)));
      if (!made) return c.toast.warn({ text: "Could not add that." });
      if (asset.kind === "video") p.select(p.scenes[p.scenes.length - 1].id);
      if (seconds == null) c.toast.warn({ text: asset.kind === "video" ? "The file's length could not be read; the clip uses the project's length." : "The file's length could not be read: the lane cannot be trimmed, and plays to the end of the file." });
    }

    const entry = { order: 10, items: () => [{ id: "bin-video", label: "Video clip from bin…", disabled: !p.project, title: p.project ? undefined : "Open a project first.", run: () => choose("video") }, { id: "bin-audio", label: "Audio track from bin…", disabled: !p.project, title: p.project ? undefined : "Open a project first.", run: () => choose("audio") }] };
    app.addMenu.push(entry);           // listed under the timeline's "＋ Add"

    // Dropping a bin tile on the timeline: a video makes a clip, a sound a lane, a picture the start of a scene (on a clip) or of a new one (beside them).
    // Where the model takes a first frame, the picture is that too; everywhere it sets the scene's shape.
    const starts = () => ((app.pipeline && (app.pipeline.view || app.pipeline.slots)()) || []).some((s) => (s.roles || []).some((r) => r.at === "assets.first_frame"));
    const startFrom = (sc, id) => { sc.source_image = id; if (starts()) sc.first_frame = id; };
    const at = (e) => (app.timelineView && app.timelineView.timeAt ? app.timelineView.timeAt(e.clientX) : app.playhead.at);
    const asset = async (item) => { let list = []; try { list = (await app.api.media()).media || []; } catch { /* the drop does nothing */ } return list.find((m) => m.id === item.id); };
    const offs = [
      onMediaDrop("lane:video", async (item, lane, e, where) => {
        const here = staying(), a = await asset(item);
        if (!a || !here()) return;
        const id = where.clipId;
        if (a.kind === "video") return add(a, here);
        if (a.kind !== "image") return c.toast.warn({ text: "A sound goes on an audio lane." });
        const hit = id && p.scenes.find((s) => s.id === id);
        if (id && !hit) return;                    // the clip it was dropped on was removed meanwhile
        if (hit) {
          if (isVideoClip(hit) || isSubclip(hit)) return c.toast.warn({ text: "Only a generated scene can start from a picture (not a video clip or a cut part)." });
          p.edit((pr) => { startFrom(pr.scenes.find((s) => s.id === id), a.id); return true; });
          return c.toast.good({ text: starts() ? "Set as that scene's first frame and aspect ratio source." : "Set as that scene's aspect ratio source: the current model takes no first frame." });
        }
        const made = p.edit((pr) => { const sc = addScene(pr); startFrom(sc, a.id); return sc; });
        if (made) p.select(made.id);
      }),
      onMediaDrop("lane:audio", async (item, lane, e) => {
        const here = staying(), start = at(e), a = await asset(item);
        if (!here()) return;
        if (!a || a.kind !== "audio") return a && c.toast.warn({ text: "Only a sound can go on an audio lane." });
        const seconds = await lengthOf(a);
        if (here()) p.edit((pr) => addAudioTrack(pr, a, start, seconds));
      }),
    ];
    return () => { offs.forEach((f) => f()); const i = app.addMenu.indexOf(entry); if (i >= 0) app.addMenu.splice(i, 1); };
  },
};
