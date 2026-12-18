// Separate audio / Remove audio: pull the picked clip's own sound onto a lane of its own, or give it back.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { hasEmbeddedAudio, removeTrack, separate, trackFor } from "../../shell/audio.js";

export default {
  id: "audio",
  mount: "timeline.toolbar",
  needs: ["project", "selection"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host);
    const draw = () => {
      const open = p.project, sc = open && sel.focus ? open.scenes.find((s) => s.id === sel.focus) : null;
      const lane = open && app.timelineAudio?.startsWith("t:") ? (open.audio_tracks || []).find((t) => t.id === app.timelineAudio.slice(2)) : open && sc ? trackFor(open, sc.id) : null;
      const original = open && app.timelineAudio?.startsWith("a:") ? open.scenes.find((s) => s.id === app.timelineAudio.slice(2)) : null;
      const source = app.timelineAudio ? original : sc;
      put(c.iconButton.toolbar({ icon: "audio", label: "Separate audio into its own track", disabled: !hasEmbeddedAudio(source, open),
          onClick: () => p.edit((pr) => separate(pr, source.id)) }).node,
        c.iconButton.toolbar({ icon: "trash", label: "Remove selected audio", tone: "danger", disabled: !lane && !original,
          onClick: () => { p.edit((pr) => { if (original) { const clip = pr.scenes.find((s) => s.id === original.id); if (!clip) return false; const separated = trackFor(pr, clip.id); if (separated) return removeTrack(pr, separated.id); clip.audio_volume = 0; return true; } return removeTrack(pr, lane.id); }); app.timelineAudio = null; app.say("timeline.audio.select"); } }).node,
        c.chip.neutral({ label: app.timelineAudio ? "Audio selected" : sel.ids.length ? `${sel.ids.length} clip${sel.ids.length > 1 ? "s" : ""} selected` : "no clip selected" }).node);
    };
    draw();
    return app.on(draw);
  },
};
