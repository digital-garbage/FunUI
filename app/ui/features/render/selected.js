// Export and Save to media bin: the picked clips, joined in timeline order, as one file. Nothing else is applied.
import { composer as c } from "../../composer/composer.js";
import { call } from "../../shell/api.js";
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

    // -> the joined file's media, or null (already told why)
    async function join() {
      const open = p.project, { clips, missing } = clipSpecs(open, new Set(sel.ids));
      if (!clips.length) return tell("Generate the picked clip(s) first, or pick a video clip that has media."), null;
      if (missing && !(await c.modal.dialogue({ title: "Some clips have no render", message: `${missing} picked clip(s) have no render yet and will be skipped. Continue with ${clips.length}?`, confirmLabel: "Continue" }).result)) return null;
      await p.flush();
      const state = await runJob(`${RENDER}/projects/${open.id}/export-clips`, { clips });
      return state.state === "done" ? state.media : (tell(state.detail || "The export failed."), null);
    }
    const run = (work) => async () => {
      if (busy) return;
      busy = true; draw();
      try { await work(); } catch (err) { tell(err.message); } finally { busy = false; draw(); }
    };
    /** The joined file stays in the bin, under Exports. */
    const keep = async (media, says = "Kept") => {
      const { media: entry } = await call("POST", `${RENDER}/import-clip`, { clip: media });
      app.say("media");
      c.toast.good({ text: `${says} in the media bin under Exports as ${entry.name}.` });
    };
    const exportIt = run(async () => {
      const media = await join();
      if (!media) return;
      app.dom.download(viewUrl(media), media.filename);          // the server's hash name, never the project's
      await keep(media, "Downloading, and kept");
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
        app.say("media");
        c.toast.good({ text: `Kept in the media bin under Exports as ${kept.name}.` });
        return;
      }
      const media = await join();
      if (media) await keep(media);
    });
    function draw() {
      const off = busy || !p.project || !sel.ids.length, lane = sound();
      put(c.button.sm({ label: "⤓ Export", tone: "ghost", disabled: off, onClick: exportIt, title: "Join the picked clips and download them (as they are: no effects, transitions or overlays, and a clip whose sound was separated is silent. Render makes the full cut)" }).node,
        c.iconButton.toolbar({ icon: "archive", label: lane ? "Keep the selected audio in the media bin, under Exports" : "Keep the selected clips in the media bin, under Exports", disabled: lane ? busy || !lane.pinned_bin_ref : off, onClick: toBin }).node,
        c.iconButton.toolbar({ icon: "camera", label: "Save the current frame to media bin", disabled: !app.monitor?.canSaveFrame?.(), onClick: () => app.monitor?.saveFrame?.() }).node);
    }
    draw();
    return app.on(draw);
  },
};
