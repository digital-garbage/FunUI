// "＋ From bin" on the timeline toolbar: a video from the media bin on Video 1, or a sound as an audio track at the playhead.
import { composer as c } from "../../composer/composer.js";
import { addVideoClip, addAudioTrack } from "../../shell/imports.js";
import { binFile } from "../../shell/binvideo.js";
import { names } from "../../shell/bin.js";
import { onMediaDrop } from "../../shell/dnd.js";
import { addScene } from "../../shell/edits.js";
import { clipsOf, dividerAt, endOf, makeRoom } from "../../shell/clips.js";
import { pick } from "../inspector/mediapick.js";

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
      let chosen;
      try {
        chosen = await pick(app.api, { title: kind === "video" ? "Add video clips" : "Add audio tracks", kinds: [kind], multiple: true, done: "Add", byName: true,
          hint: kind === "video" ? "Pick one or more, in the order they should play. They go to the end of Video 1, one after another." : "Pick one or more. Each gets a track of its own that starts at the playhead." });
      } catch (err) { return c.toast.warn({ text: `Could not read the media bin: ${err.message}` }); }
      if (!chosen || !here()) return;
      for (const id of chosen) await add({ id, kind, name: names.get(id) || "" }, here);
    }

    async function lay(sound, start, here) {
      const seconds = await lengthOf(sound);
      if (here()) p.edit((pr) => addAudioTrack(pr, sound, start, seconds));
    }

    const select = (id) => (app.selection ? app.selection.pick(id) : p.select(id));          // what was just added is picked on the timeline
    /** `start`: where on Video 1 (over what is there); `between`: at a divider, where the videos after it make room. Without them: at the end. */
    async function add(asset, here = staying(), { start = null, between = false } = {}) {
      const at = app.playhead.at, seconds = await lengthOf(asset);
      if (!here()) return;
      const made = p.edit((pr) => {
        if (asset.kind !== "video") return addAudioTrack(pr, asset, at, seconds);
        if (between) makeRoom(pr, start, seconds > 0 ? seconds : (pr.num_frames_per_scene || 97) / (pr.frame_rate || 25));
        return addVideoClip(pr, asset, seconds, start);
      });
      if (!made) return c.toast.warn({ text: "Could not add that." });
      if (asset.kind === "video" && app.selection) app.selection.pickClip(made.clip.id);
      if (seconds == null) c.toast.warn({ text: asset.kind === "video" ? "The file's length could not be read; it plays for the project's length." : "The file's length could not be read: the lane cannot be trimmed, and plays to the end of the file." });
    }

    const entry = { order: 10, items: () => [{ id: "bin-video", label: "Video from bin…", disabled: !p.project, title: p.project ? undefined : "Open a project first.", run: () => choose("video") }, { id: "bin-audio", label: "Audio track from bin…", disabled: !p.project, title: p.project ? undefined : "Open a project first.", run: () => choose("audio") }] };
    app.addMenu.push(entry);           // listed under the timeline's "＋ Add"

    // Dropping a bin tile on the timeline: a video goes on Video 1 where it was dropped, a sound gets a lane, a picture is the start of the scene it was dropped on, or of a new one beside them.
    // Where the model takes a first frame, the picture is that too; everywhere it sets the scene's shape.
    const starts = () => ((app.pipeline && (app.pipeline.view || app.pipeline.slots)()) || []).some((s) => (s.roles || []).some((r) => r.at === "assets.first_frame"));
    const startFrom = (sc, id) => { sc.source_image = id; if (starts()) sc.first_frame = id; };
    const at = (e) => (app.timelineView && app.timelineView.timeAt ? app.timelineView.timeAt(e.clientX) : app.playhead.at);
    const asset = async (item) => { let list = []; try { list = (await app.api.media()).media || []; } catch { /* the drop does nothing */ } return list.find((m) => m.id === item.id); };
    const view = () => app.timelineView || {}, reach = () => (view().reach ? view().reach() : 0.1);
    /** Where a file dropped at `sec` starts: a divider between two videos, or the place itself, stuck to an edge that is close. */
    const landing = (sec) => {
      const seam = dividerAt(p.project, sec, reach());
      if (seam !== null) return { start: seam, between: true };
      const near = [0, ...clipsOf(p.project).flatMap((k) => [k.start_sec, endOf(k)])].filter((x) => Math.abs(x - sec) <= reach()).sort((a, b) => Math.abs(a - sec) - Math.abs(b - sec))[0];
      return { start: near ?? sec };
    };
    const hover = (e) => view().markInsert && view().markInsert(e && p.project ? dividerAt(p.project, at(e), reach()) : null, "video");
    const offs = [
      onMediaDrop("lane:video", async (item, lane, e) => {
        const here = staying(), start = at(e), a = await asset(item);
        if (!a || !here()) return;
        if (a.kind === "video") return add(a, here, landing(start));
        if (a.kind === "audio") return lay(a, start, here);       // it gets a track of its own where it was dropped
        if (a.kind === "image") c.toast.warn({ text: "Video 1 takes videos. Drop a picture on the Scenes row below it: on a scene to start it from the picture, or beside them for a new scene." });
      }, undefined, hover),
      onMediaDrop("lane:scene", async (item, lane, e, where) => {
        const here = staying(), start = at(e), a = await asset(item);
        if (!a || !here()) return;
        const id = where.clipId, hit = id && p.scenes.find((s) => s.id === id);
        if (a.kind === "audio") return lay(a, start, here);
        if (a.kind === "video") return c.toast.warn({ text: "The Scenes row holds what Generate makes. Drop a video on Video 1 above it." });
        if (a.kind !== "image" || (id && !hit)) return;                    // the scene it was dropped on was removed meanwhile
        if (hit) {
          p.edit((pr) => { startFrom(pr.scenes.find((s) => s.id === id), a.id); return true; });
          return c.toast.good({ text: starts() ? "Set as that scene's first frame and aspect ratio source." : "Set as that scene's aspect ratio source: the current model takes no first frame." });
        }
        const made = p.edit((pr) => { const sc = addScene(pr); startFrom(sc, a.id); return sc; });
        if (made) select(made.id);
      }),
      onMediaDrop("lane:audio", async (item, lane, e) => {
        const here = staying(), start = at(e), a = await asset(item);
        if (!here()) return;
        if (!a || a.kind !== "audio") return a && c.toast.warn({ text: "Only a sound can go on an audio lane." });
        await lay(a, start, here);
      }),
    ];
    return () => { offs.forEach((f) => f()); const i = app.addMenu.indexOf(entry); if (i >= 0) app.addMenu.splice(i, 1); };
  },
};
