// Render: stitch the cut into one file, a video or only its sound, and keep it in the media bin.
import { offer } from "../../shell/actions.js";
import { composer as c } from "../../composer/composer.js";
import { call } from "../../shell/api.js";
import { inPlace } from "../../shell/place.js";
import { clipSpecs } from "./clips.js";
import { sizeOf } from "../../shell/frame_grid.js";
import { RENDER, followJob, runJob } from "./job.js";

const MINE = "funui.render";           // {project, job}: the render this page waits for
const LOST = "The render was cut off, because FunUI was closed or started again meanwhile. Render again when it is not under Exports in the media bin.";

export default {
  id: "render",
  mount: "timeline.actions",
  needs: ["project"],
  modules: ["render"],
  setup({ host, app }) {
    const p = app.project;
    const put = inPlace(host);
    let busy = false, node = null, status = "Rendering…";
    const tell = (text) => c.toast.warn({ text });
    // Whoever started a long job may look away: how it failed stays until it is closed or the next render starts.
    let notes = [];
    const stay = (id, tone, title, text) => { notes.push(c.notice.post({ id, tone, title, text })); };

    async function render(sound = false) {
      const open = p.project, clips = clipSpecs(open), waiting = open.scenes.filter((sc) => !sc.excluded && !(open.scene_renders || {})[sc.id]).length;
      if (!clips.length) {
        const laid = (open.overlay_tracks || []).length || (open.audio_tracks || []).length;
        if (!laid) return tell("Nothing to render: Video 1 is empty. Generate a scene first, or add a video from the media bin.");
        if (!sound && !(await c.modal.dialogue({ title: "Render without videos?", message: "There is nothing on Video 1. The video will have your overlays and sound on a black picture.", confirmLabel: "Render" }).result)) return;
      } else if (waiting) tell(`${waiting} scene${waiting === 1 ? " has" : "s have"} no video yet and ${waiting === 1 ? "is" : "are"} left out.`);
      await toTheEnd(async (onStatus) => {
        await p.stored();
        return runJob(`${RENDER}/projects/${open.id}/render`, { clips, size: sizeOf(open, app.pipeline && app.pipeline.slots && app.pipeline.slots()), real_fps: p.pref("renderRealFps", false) === true, sound_only: sound }, onStatus, (job) => kept({ project: open.id, job }));
      });
    }
    const kept = (value) => { try { if (value === undefined) return JSON.parse(sessionStorage.getItem(MINE) || "null"); if (value) sessionStorage.setItem(MINE, JSON.stringify(value)); else sessionStorage.removeItem(MINE); } catch { /* private mode */ } return null; };
    async function toTheEnd(work) {
      busy = true; status = "Rendering…"; draw();
      notes.forEach((n) => n.remove()); notes = [];
      try {
        const state = await work((next) => { const says = next.replace("Render queued", "Queued"); if (status !== says) { status = says; draw(); } });
        if (state.state !== "done") return stay("render-failed", "danger", "Render failed", state.detail || "The render failed.");
        if (app.say) app.say("media");                   // the bin shows it now
        if ((state.warnings || []).length) stay("render-warnings", "warn", "Rendered, but not everything went as asked", state.warnings.join("\n"));
        c.toast.good({ text: `Rendered: kept in the media bin under Exports as ${state.kept.name}. To save it to your computer, right-click it there.` });
      } catch (err) { stay("render-failed", "danger", "Render failed", err.status === 404 ? LOST : err.message); } finally { kept(null); busy = false; draw(); }
    }
    /** A render that was running when the page was loaded again goes on in the app: show it and tell when it is done. */
    let asked = null;
    async function pickUp() {
      const id = p.project && p.project.id;
      if (!id || id === asked) return;
      asked = id;
      const path = `${RENDER}/projects/${id}/render`;
      const { job_id: running } = await call("GET", path).catch(() => ({}));
      const mine = kept(), job = running || (mine && mine.project === id && mine.job);          // one that ended while this page was away is told too
      if (job && !busy) toTheEnd((onStatus) => followJob(path, job, onStatus));
    }
    function draw() {
      const off = busy || !p.project;
      // The label stays while it works, so the button never changes its width; what it is at is in the hint.
      node = c.button.sm({ icon: "clapper", label: "Render", tone: "render", title: busy ? status : "Join the videos on Video 1 into one file and keep it in the media bin, under Exports", busy, disabled: off, onClick: () => render(),
        menu: { title: "Choose what to render: the video, or only its sound", items: [{ id: "video", label: "Video with sound", hint: "MP4" }, { id: "sound", label: "Sound only", hint: "M4A" }], onPick: (id) => render(id === "sound") } }).node;
      put(node);
    }
    app.editorSettings.push(() => c.region.stack({ gap: "md", children: [
      c.label.section({ text: "Render" }),
      c.toggle.default({ label: "Keep the clips' own frame rate", hint: "Off: the final video uses the project's frame rate. On: it uses the fastest clip's frame rate. Clips with a different rate are adjusted to match.",
        checked: p.pref("renderRealFps", false) === true, onChange: (v) => p.setPref("renderRealFps", v) })] }));
    draw();
    pickUp();
    const offered = offer(app, { id: "render-final", hint: "Joins the whole timeline into one video.", label: "Render", icon: "clapper", run: () => { if (!busy && p.project) render(); } });
    const offeredSound = offer(app, { id: "render-sound", optIn: true, hint: "Saves only the sound of the whole timeline, as one audio file.", label: "Render sound only", icon: "audio", run: () => { if (!busy && p.project) render(true); } });
    const off = app.on(() => { pickUp(); if (Boolean(p.project) === node.disabled) draw(); });
    return () => { off(); offered(); offeredSound(); };
  },
};
