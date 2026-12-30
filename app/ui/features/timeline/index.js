// The cutting-room timeline. One hub, several features: the stage (the videos you trim, move and split, and the scenes they come from), the
// buttons that act on the cut, the zoom controls, and the count in the zone's head. They share only the app's
// selection, playhead and message bus.
import { composer as c } from "../../composer/composer.js";
import { clock } from "../../shell/scenes.js";
import * as clips from "../../shell/clips.js";
import { inPlace } from "../../shell/place.js";
import { addScene, duplicateScene, removeScene } from "../../shell/edits.js";
import { splitTrack } from "../../shell/audio.js";
import { split as splitOverlay } from "../../shell/overlays.js";
import { sceneLane, videoLane } from "./lanes.js";
import { waves } from "./wave.js";

const { totalSeconds } = clips;

/** Split at `time`: the picked sound, overlay or video; a picked scene stands for the video under the playhead; with nothing picked, everything there. */
export function splitAtSelection(project, time, { audio, overlay, clips: picked = [], scenes = [] }) {
  if (audio?.startsWith("t:")) return Boolean(splitTrack(project, audio.slice(2), time));
  if (overlay?.startsWith("o:")) return splitOverlay(project, overlay.slice(2), time);
  const video = clips.clipAt(project, time);
  let changed = Boolean(video && (!picked.length || picked.includes(video.id)) && clips.split(project, video.id, time));
  if (picked.length || scenes.length) return changed;
  for (const track of [...(project.audio_tracks || [])]) if (splitTrack(project, track.id, time)) changed = true;
  for (const item of [...(project.overlay_tracks || [])]) if (splitOverlay(project, item.id, time)) changed = true;
  return changed;
}

const ZOOM = [1, 2, 5, 10, 20, 40, 80, 160, 320];       // pixels a second: the smallest fits a cut of about 20 minutes
const stage = {
  id: "timeline",
  mount: "timeline",
  needs: ["project", "selection", "playhead"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection, head = app.playhead;
    let zoom = ZOOM.indexOf(80);
    const edit = (fn) => p.edit(fn);
    const extra = app.timelineLanes || [];       // lanes other features add: { owns(id), lanes(project), select/move/trim(id, ...) }
    const owner = (id) => extra.find((e) => e.owns(id));
    const view = c.timeline.stage({
      pxPerSecond: ZOOM[zoom],
      onSeek: (sec) => head.set(sec),
      onClear: () => sel.clear(),
      onSelect: (id, how) => {
        if (app.dom && app.dom.blur) app.dom.blur();       // the next key is for the clip, not for the prompt typed in before
        const current = app.timelineSelection.audio || app.timelineSelection.overlay;
        if (how.additive && current === id) { sel.clear(); return; }
        app.timelineSelection.overlay = null;
        app.timelineSelection.audio = null;
        const own = owner(id);
        if (own) own.select(id);
        else if (clips.clipById(p.project, id)) sel.pickClip(id, current ? {} : how, clips.clipsOf(p.project).map((k) => k.id));
        else sel.pick(id, current ? {} : how);
      },
      onActivate: (id) => { const own = owner(id); if (own?.activate) own.activate(id); },
      onMove: (id, d, ids) => { const own = owner(id); if (own) own.move(id, d); else edit((pr) => clips.move(pr, ids, d)); },
      onInsert: (id, at, ids) => edit((pr) => clips.insert(pr, ids, at)),
      onContext: (id, e) => {
        const video = clips.clipById(p.project, id), scene = !video && p.scenes.find((s) => s.id === id);
        if (!video && !scene) return;
        const more = video ? (app.videoMenu || []).flatMap((f) => { try { return f({ media: video.media, media_ref: video.media_ref, sceneId: video.scene_id }) || []; } catch { return []; } }) : [];
        const own = video ? more : [{ id: "duplicate", label: "Duplicate", run: () => { const made = edit((pr) => duplicateScene(pr, id)); if (made) sel.pick(made.id); } }];
        const items = [...own, { id: "remove", label: "Remove", danger: true, run: (video ? clipActions(video) : sceneActions(scene))[0].onClick }];
        c.menu.context({ x: e.clientX, y: e.clientY, items: items.map(({ run, ...item }) => item), onPick: (picked) => items.find((x) => x.id === picked)?.run() });
      },
      onTrim: (id, edge, d) => {
        const own = owner(id);
        if (own) return own.trim(id, edge, d);
        return edit((pr) => (edge === "slip" ? clips.slip(pr, id, d) : clips.trim(pr, id, edge, d)));       // slip slides what plays, not the length
      },
    });
    const wave = waves(app.api && app.api.soundPeaks, () => draw());
    const clipActions = (k) => [{ label: "Remove", title: "Take this video off the timeline. Its scene keeps it as a take.", onClick: () => edit((pr) => clips.removeClips(pr, [k.id])) }];
    const sceneActions = (sc) => [{ label: "Remove", title: "Remove this scene. A video it already made stays on Video 1.", onClick: () => edit((pr) => removeScene(pr, sc.id)) }];
    const draw = () => {
      const open = p.project, { audio, overlay } = app.timelineSelection;
      if (!open) return view.setLanes([]);
      const shown = !(audio || overlay), picked = shown ? sel.ids : [];
      const lanes = [videoLane(open, shown ? sel.clips : [], shown ? sel.clip : null, clipActions, (k) => (app.clipTags || []).flatMap((f) => { try { return f(k); } catch { return []; } })),
        sceneLane(open, picked, picked.includes(sel.focus) ? sel.focus : null, sceneActions),
        ...extra.flatMap((e) => { try { return e.lanes(open); } catch { return []; } })].filter(Boolean);
      view.setLanes(lanes.map((lane) => ({ ...lane, clips: lane.clips.map((k) => (k.sound ? { ...k, wave: wave(k.sound) } : k)) })));
    };
    // The cut got shorter behind the playhead: it goes to the new end, or the timeline and the preview would show a place where nothing is.
    let long = p.project ? totalSeconds(p.project) : 0;
    const keepInside = () => { const total = p.project ? totalSeconds(p.project) : 0, was = long; long = total; if (head.at > total && head.at <= was + 0.001) head.set(total); };
    const setZoom = (z) => { zoom = Math.min(ZOOM.length - 1, Math.max(0, z)); view.setZoom(ZOOM[zoom]); };
    host.append(view.node);
    if (app.timelineView) Object.assign(app.timelineView, { timeAt: view.timeAt, markInsert: view.markInsert, reach: () => 10 / ZOOM[zoom] });       // so a drop can say where on the timeline it landed, and show where it would go in between
    const offRun = app.generate && app.generate.subscribe ? app.generate.subscribe(draw) : null;
    const off = [app.on((what) => {
      if (what === "open" || what === "select") { app.timelineSelection.audio = null; app.timelineSelection.overlay = null; }
      if (what === "step" && p.project) {              // what was picked may not exist in this version
        const pick = app.timelineSelection, has = (list, id) => (list || []).some((x) => x.id === id);
        if (pick.audio && pick.audio.startsWith("t:") && !has(p.project.audio_tracks, pick.audio.slice(2))) pick.audio = null;
        if (pick.overlay && !has(p.project.overlay_tracks, pick.overlay)) pick.overlay = null;
      }
      keepInside();
      if (what === "zoom.in") setZoom(zoom + 1); else if (what === "zoom.out") setZoom(zoom - 1);
      else if (what === "zoom.fit") { const total = p.project ? totalSeconds(p.project) : 0; const fit = ZOOM.filter((z) => z * (total + 2) <= view.node.clientWidth); setZoom(fit.length ? ZOOM.indexOf(fit[fit.length - 1]) : 0); }
      else draw();
    }), head.on((sec) => view.setPlayhead(sec, true))];
    draw();
    return () => { off.forEach((f) => f()); if (typeof offRun === "function") offRun(); view.destroy(); };
  },
};

// Add / Split / Remove, the timecode, and how many clips are picked.
const tools = {
  id: "timeline-tools",
  mount: "timeline.toolbar",
  needs: ["project", "selection", "playhead"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection, head = app.playhead;
    const put = inPlace(host);
    const split = () => {
      if (!p.project) return;
      const target = { ...app.timelineSelection, clips: sel.clips, scenes: sel.ids };
      if (!p.edit((pr) => splitAtSelection(pr, head.at, target))) c.toast.warn({ text: target.audio || target.overlay ? "Place the playhead inside the picked track to split it." : sel.clips.length ? "Split cuts the picked video: move the playhead inside it, or pick the video under the playhead." : "Place the playhead inside a video or track you can split." });
    };
    const splitButton = c.button.sm({ label: "Split", tone: "ghost", title: "Split the picked video at the playhead (S). With nothing picked: everything under the playhead.", onClick: split });
    // One "Add" for everything that can go on the timeline: a scene, a clip or sound from the bin, an effect, an overlay.
    const addButton = c.button.menu({ icon: "plus", label: "Add", tone: "ghost", onClick: () => {
      const groups = [...(app.addMenu || [])].sort((a, b) => a.order - b.order).map((g) => { try { return g.items(); } catch { return []; } }).filter((g) => g.length);
      const items = [{ id: "scene", label: "Scene", disabled: !p.project, run: () => { const sc = p.edit((pr) => addScene(pr)); if (sc) sel.pick(sc.id); } },
        ...groups.flatMap((g) => [{ separator: true }, ...g])];
      c.menu.dropdown({ anchor: addButton, items, onPick: (id) => { const hit = items.find((i) => i.id === id); if (hit && hit.run) hit.run(); } });
    } });
    const time = c.hint.default({ text: "" });
    const tick = () => time.setText(`${clock(head.at)} / ${clock(p.project ? totalSeconds(p.project) : 0)}`);
    const draw = () => {
      const open = p.project;
      if (addButton.setDisabled) addButton.setDisabled(!open);
      splitButton.setDisabled(!open);
      tick();
      put(time.node, addButton.node, splitButton.node);
    };
    draw();
    const off = [app.on((what) => (what === "split" ? split() : draw())), head.on(tick)];
    return () => off.forEach((f) => f());
  },
};

// The shortcut help (a "?" that opens a pop-up) and the zoom controls, at the end of the same row.
const KEYS = [["J", "Back 1 s"], ["K", "Pause"], ["L", "Play"], ["S", "Split at the playhead"], ["I / O", "Jump to start / end of the picked clip"], ["+ / −", "Zoom"]];
const zoom = {
  id: "timeline-zoom",
  mount: "timeline.toolbar.end",
  needs: ["say"],
  setup({ host, app }) {
    const b = (label, what, title) => c.button.sm({ label, tone: "ghost", title, onClick: () => app.say(what) }).node;
    let pop = null;
    const help = c.hintMark.default({ label: "Keyboard shortcuts", onClick: () => {
      if (pop) return pop.close();
      pop = c.popover.anchored({ anchor: help, side: "top", align: "end", onClose: () => { pop = null; },
        body: c.keys.list({ label: "Timeline keys", rows: KEYS }) });
    } });
    host.append(help.node,
      b("−", "zoom.out", "Zoom out"), b("＋", "zoom.in", "Zoom in"), b("fit", "zoom.fit", "Fit the cut to the window"));
  },
};

// "4 scenes · 3 videos" in the row with the hint and zoom. The selection and the total time are already in the tools row.
const count = {
  id: "timeline-count",
  mount: "timeline.toolbar.end",
  needs: ["project"],
  setup({ host, app }) {
    const p = app.project;
    const put = inPlace(host);
    const draw = () => {
      const open = p.project, count = (list, one) => { const n = (list || []).length; return `${n} ${one}${n === 1 ? "" : "s"}`; };
      put(c.hint.default({ text: open ? `${count(open.scenes, "scene")} · ${count(open.video_clips, "video")}` : "" }).node);
    };
    draw();
    return app.on(draw);
  },
};

export default [stage, tools, zoom, count];
