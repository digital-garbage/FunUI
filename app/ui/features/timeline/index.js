// The cutting-room timeline. One hub, several features: the stage (clips you trim, reorder, split), the buttons
// that act on the cut, the zoom controls, and the count in the zone's head. They share only the app's
// selection, playhead and message bus.
import { composer as c } from "../../composer/composer.js";
import { segments, totalSeconds, clock, isVideoClip, LTX_GRID } from "../../shell/scenes.js";
import { gridOf } from "../../shell/frame_grid.js";

const gridFor = (app) => gridOf(app.pipeline && app.pipeline.slots()) || LTX_GRID;       // trims and cuts land on frame counts this model can make
import { inPlace } from "../../shell/place.js";
import * as edits from "../../shell/edits.js";
import { separate, splitTrack } from "../../shell/audio.js";
import { split as splitOverlay } from "../../shell/overlays.js";
import { videoLane, audioLane, framesAt } from "./lanes.js";

export const clipAtPlayhead = (project, time) => segments(project).find((s) => s.kind === "scene" && time > s.start && time < s.start + s.dur);

export function splitAtSelection(project, time, { audio, overlay, ids, grid }) {
  if (audio?.startsWith("t:")) return Boolean(splitTrack(project, audio.slice(2), time));
  if (overlay?.startsWith("o:")) return splitOverlay(project, overlay.slice(2), time);
  const video = clipAtPlayhead(project, time);
  if (audio?.startsWith("a:")) {
    if (!video || video.id !== audio.slice(2) || time - video.start <= 0.05 || video.start + video.dur - time <= 0.05) return false;
    const track = separate(project, video.id);
    return Boolean(track && splitTrack(project, track.id, time));
  }
  let changed = Boolean(video && (!ids.length || ids.includes(video.id)) &&
    edits.split(project, video.id, framesAt(video.scene, project, time - video.start), isVideoClip(video.scene) ? { step: 1, base: 1 } : grid));
  if (ids.length) return changed;
  for (const track of [...(project.audio_tracks || [])]) if (splitTrack(project, track.id, time)) changed = true;
  for (const item of [...(project.overlay_tracks || [])]) if (splitOverlay(project, item.id, time)) changed = true;
  return changed;
}

const ZOOM = [20, 40, 80, 160, 320];
const sceneIds = (p) => segments(p).filter((s) => s.kind === "scene").map((s) => s.id);

const stage = {
  id: "timeline",
  mount: "timeline",
  needs: ["project", "selection", "playhead"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection, head = app.playhead;
    let zoom = 2;
    const edit = (fn) => p.edit(fn);
    const extra = app.timelineLanes || [];       // lanes other features add: { owns(id), lanes(project), select/move/trim(id, ...) }
    const owner = (id) => extra.find((e) => e.owns(id));
    const view = c.timeline.stage({
      pxPerSecond: ZOOM[zoom],
      onSeek: (sec) => head.set(sec),
      onClear: () => sel.clear(),
      onSelect: (id, how) => {
        const current = app.timelineSelection.audio || app.timelineSelection.overlay;
        if (how.additive && current === id) { sel.clear(); return; }
        app.timelineSelection.overlay = null;
        if (id.startsWith("a:") || id.startsWith("t:")) { app.timelineSelection.audio = id; app.say("timeline.audio.select"); }
        else {
          app.timelineSelection.audio = null;
          const own = owner(id);
          if (own) own.select(id); else sel.pick(id, current ? {} : how, sceneIds(p.project));
        }
      },
      onActivate: (id) => { const own = owner(id); if (own?.activate) own.activate(id); },
      onMove: (id, d) => { const own = owner(id); if (own) own.move(id, d); },
      onTrim: (id, edge, d) => {
        const own = owner(id);
        if (own) return own.trim(id, edge, d);
        if (edge === "slip") return edit((pr) => Boolean(((pr.scene_renders || {})[id] || {}).media) && edits.slip(pr, id, d));       // slides what plays; only a rendered clip has more to show
        const dur = segments(p.project).find((s) => s.id === id).dur;
        edit((pr) => edge === "out" ? edits.resize(pr, id, dur + d, gridFor(app)) : d > 0 && edits.trimLeft(pr, id, d, gridFor(app)));   // the left edge only cuts in
      },
      onNudge: (id, sec) => edit((pr) => edits.nudge(pr, id, sec)),
      onReorder: (id, index) => edit((pr) => {      // the stage counts ghosts and pauses too; the cut counts scenes
        const all = segments(pr).filter((s) => s.id !== id);
        return edits.reorder(pr, id, all.slice(0, index).filter((s) => s.kind === "scene").length, sceneIds(pr));
      }),
    });
    const clipActions = (sc) => [{ label: "Remove", title: "Remove this clip", onClick: () => edit((pr) => edits.removeScene(pr, sc.id)) }];
    const ghostActions = (g) => [{ label: "✕", title: "Remove from the timeline",
      onClick: () => edit((pr) => { pr.scene_ghosts = (pr.scene_ghosts || []).filter((x) => x.id !== g.id); return true; }) }];

    // A removed scene leaves no ghost; any left in a project from before are gone at once.
    const sweep = () => {
      const open = p.project;
      if (!open) return;
      if ((open.scene_ghosts || []).length) edit((pr) => edits.dropEmptyGhosts(pr));
    };
    const draw = () => { sweep(); const open = p.project; view.setLanes(open ? [videoLane(open, app.timelineSelection.audio || app.timelineSelection.overlay ? [] : sel.ids, app.timelineSelection.audio || app.timelineSelection.overlay || !sel.ids.includes(sel.focus) ? null : sel.focus, clipActions, ghostActions, (sc) => (app.clipTags || []).flatMap((f) => { try { return f(sc); } catch { return []; } })), audioLane(open, sel.ids, app.timelineSelection.audio), ...extra.flatMap((e) => { try { return e.lanes(open); } catch { return []; } })].filter(Boolean) : []); };       // a feature's lanes failing must not stop the baseline's
    const setZoom = (z) => { zoom = Math.min(ZOOM.length - 1, Math.max(0, z)); view.setZoom(ZOOM[zoom]); };
    host.append(view.node);
    if (app.timelineView) app.timelineView.timeAt = view.timeAt;       // so a drop can say where on the timeline it landed
    const offRun = app.generate && app.generate.subscribe ? app.generate.subscribe(draw) : null;
    const off = [app.on((what) => {
      if (what === "open" || what === "select") { app.timelineSelection.audio = null; app.timelineSelection.overlay = null; }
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
      const target = { audio: app.timelineSelection.audio, overlay: app.timelineSelection.overlay, ids: sel.ids, grid: gridFor(app) };
      if (!p.edit((pr) => splitAtSelection(pr, head.at, target))) c.toast.warn({ text: "Place the playhead inside a clip or track you can split." });
    };
    const splitButton = c.button.sm({ label: "Split", tone: "ghost", title: "Split at the playhead (S)", onClick: split });
    // One "Add" for everything that can go on the timeline: a scene, a clip or sound from the bin, an effect, an overlay.
    const addButton = c.button.menu({ icon: "plus", label: "Add", tone: "ghost", onClick: () => {
      const groups = [...(app.addMenu || [])].sort((a, b) => a.order - b.order).map((g) => { try { return g.items(); } catch { return []; } }).filter((g) => g.length);
      const items = [{ id: "scene", label: "Scene", disabled: !p.project, run: () => { const sc = p.edit((pr) => edits.addScene(pr)); if (sc) sel.pick(sc.id); } },
        ...groups.flatMap((g) => [{ separator: true }, ...g])];
      c.menu.dropdown({ anchor: addButton, items, onPick: (id) => { const hit = items.find((i) => i.id === id); if (hit && hit.run) hit.run(); } });
    } });
    const draw = () => {
      const open = p.project;
      if (addButton.setDisabled) addButton.setDisabled(!open);
      splitButton.setDisabled(!open);
      put(c.hint.default({ text: `${clock(head.at)} / ${clock(open ? totalSeconds(open) : 0)}` }).node,
        addButton.node, splitButton.node);
    };
    draw();
    const off = [app.on((what) => (what === "split" ? split() : draw())), head.on(draw)];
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
