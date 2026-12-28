// The Properties zone: Project and Scene tabs, titled for what they show.
import { composer as c } from "../../composer/composer.js";
import { effFrames, effFps, sceneNo } from "../../shell/scenes.js";
import { sceneRows, fitSlot } from "./scene.js";
import { rememberFolds } from "./fold.js";
import { foldMemory } from "../../shell/folds.js";
import { bin } from "../../shell/bin.js";
import { projectRows, homed } from "./project.js";
import { gridOf, learnGrid, makesPictures } from "../../shell/frame_grid.js";
import { shownScene, shownVideo } from "../../shell/selection.js";

export default {
  id: "inspector",
  mount: "inspector",
  needs: ["project", "dom"],
  setup({ host, app }) {
    const p = app.project;
    rememberFolds(foldMemory(() => p.project && p.project.id));
    let tab = "scene", key = "";
    const body = c.region.stack({ gap: "sm", label: "Properties", padEnd: true });
    const tabs = c.segmented.sm({ label: "Properties", options: [{ value: "project", label: "Project" }, { value: "scene", label: "Scene" }], value: tab,
      onChange: (v) => { tab = v; draw(true); } });
    host.append(tabs.node, body.node);

    // The Scene tab shows the scene picked on the timeline, or the picked video with the scene that made it, and none while nothing is picked there.
    const shown = () => (!app.selection ? p.selected : shownScene(app)), video = () => (app.selection ? shownVideo(app) : null);
    const titled = () => {
      const sc = shown();
      if (tab === "project" || !sc) return app.title && app.title("inspector", tab === "project" ? "Project" : video() ? "Video" : "Scene");
      app.title && app.title("inspector", `Scene · ${sceneNo(p.project, sc.id)}${video() ? " and its video" : ""}`);
    };
    const sections = app.sceneSections || [];       // extra rows other features put under the scene's own: { rows(scene, project), key(scene, project), video?: also for a picked video that no scene made (scene is null then) }
    // The scene's text is in the key, so an edit made elsewhere (the Story box) is shown -- but not while this panel's
    // own box is being typed in: that would rebuild it under the caret. It catches up when the focus leaves.
    let shownText, shownWords;
    const words = (open) => JSON.stringify([open.name, open.anchor, open.negative, open.postfix]);      // the Project tab's own boxes, held the same way
    const typing = () => app.dom.typingIn(body.node);
    // Catch up once focus leaves the panel. Focus moving to a button or select inside it is a click under way: rebuilding
    // between its mouse-down and mouse-up dropped the click; the change it makes redraws afterwards anyway.
    body.node.addEventListener("focusout", (e) => { if (!(e.relatedTarget && body.node.contains(e.relatedTarget))) setTimeout(() => { if (!typing()) draw(); }); });
    function draw(force) {      // not on every keystroke: that would rebuild the box being typed in
      const sc = shown(), open = p.project, slots = app.pipeline && (app.pipeline.view || app.pipeline.slots)();
      learnGrid(app.api, slots).then((learned) => { if (learned) draw(true); });      // the length arrows follow the model's frame grid once its node is described
      const next = `${tab}|${open && open.id}|${sc && sc.id}|${JSON.stringify(gridOf(slots))}|${makesPictures(slots)}|${((fitSlot(slots) || {}).inputs || {}).fit}|${((fitSlot(slots) || {}).inputs || {}).align}|${Object.keys((app.pipeline && app.pipeline.skipped && app.pipeline.skipped()) || {}).join()}|${tab === "project" && open ? [typing() ? shownWords : (shownWords = words(open)), (open.editor_settings || {}).shot_numbers, open.num_frames_per_scene, open.frame_rate, JSON.stringify(open.video || {}), JSON.stringify(open.video_input || {}), open.video_input_from, open.postfix_enabled !== false, JSON.stringify(homed(app)), open.export_size_from, open.width, open.height, open.resolution_basis, open.scenes.map((s) => s.frames_mode === "custom"), (open.video_clips || []).map((k) => [k.id, k.start_sec, k.excluded]).join(), open.scenes.length] : ""}|${tab === "scene" && sc && open ? [effFrames(sc, open), effFps(sc, open), p.scenes.indexOf(sc), sc.frames_mode, sc.fps_mode, p.scenes.length, sc.source_image, sc.first_frame, sc.last_frame, JSON.stringify(sc.guide_frames || []), (sc.references || []).join(), JSON.stringify(open.fixed_references || {}), JSON.stringify(sc.video_input || {}), JSON.stringify(open.video_input || {}), open.video_input_from, sc.excluded, typeof sc.anchor, typing() ? shownText : (shownText = JSON.stringify([sc.text, sc.anchor])), ((open.scene_renders || {})[sc.id] || {}).durationSec, Boolean(((open.scene_renders || {})[sc.id] || {}).media), bin.version, ...sections.map((s) => { try { return s.key(sc, open); } catch { return ""; } })] : tab === "scene" && open && video() ? sections.filter((s) => s.video).map((s) => s.key(null, open)).join() : ""}`;
      titled();
      if (!force && next === key) return;
      key = next;
      body.set(tab !== "scene" ? projectRows(p, slots, app.api, app) : !sc && !video() && p.selected ? [c.emptyState.default({ icon: "film", title: "Nothing picked", hint: "Click a scene or a video on the timeline to see its settings." })]
        : [...(sc || !video() ? sceneRows(p, app) : []), ...sections.filter((s) => (sc ? true : video() && s.video)).flatMap((s) => { try { return s.rows(sc, p.project); } catch (err) { console.error(err); return []; } })]);
    }
    draw(true);
    const offSlots = app.pipeline && app.pipeline.subscribe ? app.pipeline.subscribe(() => draw(true)) : null;     // the pipeline arrives after the project
    const offApp = app.on((what) => {
      if (what === "tour.start") {                                      // the tour begins at the scene's Prompt box, so a clip is picked for it
        if (app.selection && p.selected && !shown()) app.selection.pick(p.selectedId);
        if (tab !== "scene") { tab = "scene"; tabs.setValue("scene"); return draw(true); }
      }          // the tour begins at the scene's Prompt box
      draw(what === "open" || what === "step");
    });
    const offSel = app.selection && app.selection.on ? app.selection.on(() => draw()) : null;                      // picking and unpicking on the timeline
    return () => { offApp(); if (offSlots) offSlots(); if (offSel) offSel(); };
  },
};
