// The cutting-room timeline. One hub, several features: the stage (clips you trim, reorder, split), the buttons
// that act on the cut, the zoom controls, and the count in the zone's head. They share only the app's
// selection, playhead and message bus.
import { composer as c } from "../../composer/composer.js";
import { segments, totalSeconds, clock, isVideoClip, LTX_GRID } from "../../shell/scenes.js";

const TRIM_GRID = LTX_GRID;       // trims and cuts move in short steps on every model: a made clip is longer and is played up to its cut
import { inPlace } from "../../shell/place.js";
import * as edits from "../../shell/edits.js";
import { splitTrack } from "../../shell/audio.js";
import { split as splitOverlay } from "../../shell/overlays.js";
import { videoLane, framesAt } from "./lanes.js";
import { waves } from "./wave.js";

export const clipAtPlayhead = (project, time) => segments(project).find((s) => s.kind === "scene" && time > s.start && time < s.start + s.dur);

export function splitAtSelection(project, time, { audio, overlay, ids, grid }) {
  if (audio?.startsWith("t:")) return Boolean(splitTrack(project, audio.slice(2), time));
  if (overlay?.startsWith("o:")) return splitOverlay(project, overlay.slice(2), time);
  const video = clipAtPlayhead(project, time);
  const selectedVideos = ids;
  let changed = Boolean(video && (!selectedVideos.length || selectedVideos.includes(video.id)) &&
    edits.split(project, video.id, framesAt(video.scene, project, time - video.start), isVideoClip(video.scene) ? { step: 1, base: 1 } : grid));
  if (selectedVideos.length) return changed;
  for (const track of [...(project.audio_tracks || [])]) if (splitTrack(project, track.id, time)) changed = true;
  for (const item of [...(project.overlay_tracks || [])]) if (splitOverlay(project, item.id, time)) changed = true;
  return changed;
}

const ZOOM = [1, 2, 5, 10, 20, 40, 80, 160, 320];       // pixels a second: the smallest fits a cut of about 20 minutes
const sceneIds = (p) => segments(p).filter((s) => s.kind === "scene").map((s) => s.id);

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
        if (own) own.select(id); else sel.pick(id, current ? {} : how, sceneIds(p.project));
      },
      onActivate: (id) => { const own = owner(id); if (own?.activate) own.activate(id); },
      onMove: (id, d) => { const own = owner(id); if (own) own.move(id, d); },
      onTrim: (id, edge, d) => {
        const own = owner(id);
        if (own) return own.trim(id, edge, d);
        if (edge === "slip") return edit((pr) => Boolean(((pr.scene_renders || {})[id] || {}).media) && edits.slip(pr, id, d));       // slides what plays; only a rendered clip has more to show
        const dur = segments(p.project).find((s) => s.id === id).dur;
        edit((pr) => edge === "out" ? edits.resize(pr, id, dur + d, TRIM_GRID) : d > 0 && edits.trimLeft(pr, id, d, TRIM_GRID));   // the left edge only cuts in
      },
      onNudge: (id, sec) => edit((pr) => edits.nudge(pr, id, sec)),
      onReorder: (id, index, ids = [id]) => edit((pr) => {      // the stage counts pauses too; the cut counts scenes
        const all = segments(pr).filter((s) => !ids.includes(s.id));
        return edits.reorder(pr, ids, all.slice(0, index).filter((s) => s.kind === "scene").length, sceneIds(pr));
      }),
    });
    const wave = waves(app.api && app.api.soundPeaks, () => draw());
    const clipActions = (sc) => [{ label: "Remove", title: "Remove this clip", onClick: () => edit((pr) => edits.removeScene(pr, sc.id)) }];
    const draw = () => {
      const open = p.project, { audio, overlay } = app.timelineSelection;
      if (!open) return view.setLanes([]);
      const picked = audio || overlay ? [] : sel.ids;
      const focus = picked.includes(sel.focus) ? sel.focus : null;
      const lanes = [videoLane(open, picked, focus, clipActions, (sc) => (app.clipTags || []).flatMap((f) => { try { return f(sc); } catch { return []; } })),
        ...extra.flatMap((e) => { try { return e.lanes(open); } catch { return []; } })].filter(Boolean);
      view.setLanes(lanes.map((lane) => ({ ...lane, clips: lane.clips.map((k) => (k.sound ? { ...k, wave: wave(k.sound) } : k)) })));
    };
    // The cut got shorter behind the playhead: it goes to the new end, or the timeline and the preview would show a place where nothing is.
    let long = p.project ? totalSeconds(p.project) : 0;
    const keepInside = () => { const total = p.project ? totalSeconds(p.project) : 0, was = long; long = total; if (head.at > total && head.at <= was + 0.001) head.set(total); };
    const setZoom = (z) => { zoom = Math.min(ZOOM.length - 1, Math.max(0, z)); view.setZoom(ZOOM[zoom]); };
    host.append(view.node);
    if (app.timelineView) app.timelineView.timeAt = view.timeAt;       // so a drop can say where on the timeline it landed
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
      const target = { ...app.timelineSelection, ids: sel.ids, grid: TRIM_GRID };
      if (!p.edit((pr) => splitAtSelection(pr, head.at, target))) c.toast.warn({ text: sel.ids.length && !target.audio && !target.overlay ? "Split cuts the picked clip: move the playhead inside it, or pick the clip under the playhead." : "Place the playhead inside a clip or track you can split." });
    };
    const splitButton = c.button.sm({ label: "Split", tone: "ghost", title: "Split the picked clip at the playhead (S). With nothing picked: everything under the playhead.", onClick: split });
    // One "Add" for everything that can go on the timeline: a scene, a clip or sound from the bin, an effect, an overlay.
    const addButton = c.button.menu({ icon: "plus", label: "Add", tone: "ghost", onClick: () => {
      const groups = [...(app.addMenu || [])].sort((a, b) => a.order - b.order).map((g) => { try { return g.items(); } catch { return []; } }).filter((g) => g.length);
      const items = [{ id: "scene", label: "Scene", disabled: !p.project, run: () => { const sc = p.edit((pr) => edits.addScene(pr)); if (sc) sel.pick(sc.id); } },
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
const KEYS = [["J", "Back 1 s"], ["K", "Pause"], ["L", "Play"], ["S", "Split at the playhead"], ["I / O", "Jump to clip start / end"], ["+ / −", "Zoom"]];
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

// "4 clips · 3 active" in the row with the hint and zoom. The selection and the total time are already in the tools row.
const count = {
  id: "timeline-count",
  mount: "timeline.toolbar.end",
  needs: ["project"],
  setup({ host, app }) {
    const p = app.project;
    const put = inPlace(host);
    const draw = () => {
      const open = p.project, scenes = open ? open.scenes : [];
      put(c.hint.default({ text: `${scenes.length} ${scenes.length === 1 ? "clip" : "clips"}` }).node);
    };
    draw();
    return app.on(draw);
  },
};

export default [stage, tools, zoom, count];
