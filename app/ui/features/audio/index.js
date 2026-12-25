// Separate audio / Remove audio: pull the picked clip's own sound onto a lane of its own, or give it back.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { shownClip } from "../../shell/selection.js";
import { detachLegacyAudio, hasEmbeddedAudio, prepareAudio, removeTrack, separate } from "../../shell/audio.js";

export default {
  id: "audio",
  mount: "timeline.toolbar",
  needs: ["project", "selection", "api"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host);
    let separating = false;
    async function detach(open, id) {
      if (separating) return;
      separating = true;
      draw();
      try {
        const prepared = await prepareAudio(open, id, app.api);
        if (p.project?.id !== open.id) return;
        if (!prepared?.mediaId) return c.toast.warn({ text: "This video has no audio to separate." });
        if (p.edit((pr) => separate(pr, id, prepared))) app.say("media");
      } catch (err) {
        c.toast.warn({ text: `Could not separate audio: ${err.message}` });
      } finally { separating = false; draw(); }
    }
    const draw = () => {
      const open = p.project, sc = shownClip(app);
      const selectedAudio = app.timelineSelection.audio;
      const lane = open && selectedAudio?.startsWith("t:") ? (open.audio_tracks || []).find((t) => t.id === selectedAudio.slice(2)) : null;

      put(c.iconButton.toolbar({ icon: "audio", label: "Separate audio into its own track", title: separating ? "Separating…" : !sc ? "Pick a clip on the timeline to separate its sound." : hasEmbeddedAudio(sc, open) ? undefined : "This clip has no sound to separate.", disabled: separating || !hasEmbeddedAudio(sc, open),
          onClick: () => detach(open, sc.id) }).node,
        c.iconButton.toolbar({ icon: "trash", label: "Remove selected audio", title: lane ? undefined : "Pick an audio track on the timeline to remove it.", tone: "danger", disabled: !lane,
          onClick: () => { p.edit((pr) => removeTrack(pr, selectedAudio.slice(2))); app.timelineSelection.audio = null; app.say("timeline.audio.select"); } }).node,
        c.chip.neutral({ label: app.timelineSelection.audio ? "Audio selected" : app.timelineSelection.overlay ? "Overlay selected" : sel.ids.length ? `${sel.ids.length} clip${sel.ids.length > 1 ? "s" : ""} selected` : "no clip selected" }).node);
    };
    const recovered = new WeakSet();
    async function recover() {
      const open = p.project;
      if (!open || recovered.has(open)) return;
      recovered.add(open);
      p.addMade(detachLegacyAudio);                  // the app's own upkeep: no step of Undo
      const here = () => p.project?.id === open.id;
      for (const old of [...(open.audio_tracks || [])]) {
        if (old.kind !== "detached" || !old.pinned_media || old.pinned_bin_ref) continue;
        if (!here()) return;
        try {
          const { media } = await app.api.extractAudio(old.pinned_media);
          if (!here()) return;
          if (!media?.id) continue;
          const file = old.pinned_media.filename;
          p.addMade((pr) => {
            const track = (pr.audio_tracks || []).find(t => t.id === old.id && !t.pinned_bin_ref && t.pinned_media?.filename === file);
            if (track) Object.assign(track, { pinned_bin_ref: media.id, pinned_media: null });
            return Boolean(track);
          });
          app.say("media");
        } catch { /* the track remains in the project; preview and export report unavailable source files */ }
      }
    }
    draw();
    recover();
    return app.on(what => { if (what === "open") recover(); draw(); });
  },
};
