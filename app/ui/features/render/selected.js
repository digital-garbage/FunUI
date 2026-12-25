// Export and Save to media bin: the picked clips, joined in timeline order, as one file. Nothing else is applied.
import { composer as c } from "../../composer/composer.js";
import { viewUrl } from "../../shell/run.js";
import { inPlace } from "../../shell/place.js";
import { clipSpecs } from "./clips.js";
import { RENDER, runJob } from "./job.js";

export default {
  id: "render-selected",
  mount: "timeline.toolbar",
  needs: ["project", "selection", "dom", "api"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host);
    let busy = false;
    const tell = (text) => c.toast.warn({ text });
    let failure = null;
    const failed = (text) => { failure = c.notice.post({ id: "export-failed", tone: "danger", title: "Export failed", text }); };       // stays until it is closed or the next try

    // -> the joined file ({media, kept: its entry in the bin, under Exports}), or null (already told why)
    async function join() {
      const open = p.project, { clips, missing } = clipSpecs(open, new Set(sel.ids));
      if (!clips.length) return tell("Generate the picked clip(s) first, or pick a video clip that has media."), null;
      if (missing && !(await c.modal.dialogue({ title: "Some clips have no render", message: `${missing} picked clip(s) have no render yet and will be skipped. Continue with ${clips.length}?`, confirmLabel: "Continue" }).result)) return null;
      await p.stored();
      const state = await runJob(`${RENDER}/projects/${open.id}/export-clips`, { clips });
      return state.state === "done" ? state : (failed(state.detail || "The export failed."), null);
    }
    const run = (work) => async () => {
      if (busy) return;
      busy = true; draw();
      if (failure) { failure.remove(); failure = null; }
      try { await work(); } catch (err) { failed(err.message); } finally { busy = false; draw(); }
    };
    const told = (kept, says = "Kept") => {
      app.say("media");
      c.toast.good({ text: `${says} in the media bin under Exports as ${kept.name}.` });
    };
    const exportIt = run(async () => {
      const done = await join();
      if (!done) return;
      app.dom.download(viewUrl(done.media), done.media.filename);          // the server's hash name, never the project's
      told(done.kept, "Downloading, and kept");
    });
    // the sound picked on an audio lane, or null: a clip and a sound are never picked together
    const sound = () => {
      const at = app.timelineSelection?.audio;
      return (at?.startsWith("t:") && (p.project?.audio_tracks || []).find((t) => t.id === at.slice(2))) || null;
    };
    const toBin = run(async () => {
      const lane = sound();
      if (lane) {
        const { media: kept } = await app.api.soundToBin(lane.pinned_bin_ref, `${p.project.name || "Project"} ${lane.label || "audio"}.m4a`);
        told(kept);
        return;
      }
      const done = await join();
      if (done) told(done.kept);
    });
    function draw() {
      const off = busy || !p.project || !sel.ids.length, lane = sound(), why = busy ? "Working on the last one…" : !p.project ? "Open a project first." : !sel.ids.length ? "Pick a clip on the timeline first." : undefined;
      put(c.button.sm({ label: "⤓ Export", tone: "ghost", disabled: off, onClick: exportIt, title: why || "Join the picked clips and download them (as they are: no effects, transitions or overlays, and a clip whose sound was separated is silent. Render makes the full cut)" }).node,
        c.iconButton.toolbar({ icon: "archive", label: lane ? "Keep the selected audio in the media bin, under Exports" : "Keep the selected clips in the media bin, under Exports", title: lane ? (lane.pinned_bin_ref ? undefined : "This track has no sound file of its own to keep.") : why, disabled: lane ? busy || !lane.pinned_bin_ref : off, onClick: toBin }).node,
        c.iconButton.toolbar({ icon: "camera", label: "Save the current frame to media bin", title: app.monitor?.canSaveFrame?.() ? undefined : "There is no picture in the preview to save.", disabled: !app.monitor?.canSaveFrame?.(), onClick: () => app.monitor?.saveFrame?.() }).node);
    }
    draw();
    return app.on(draw);
  },
};
