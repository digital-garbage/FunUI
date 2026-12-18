// Separate audio / Remove audio: pull the picked clip's own sound onto a lane of its own, or give it back.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { hasEmbeddedAudio, removeSelectedAudio, separate } from "../../shell/audio.js";

export default {
  id: "audio",
  mount: "timeline.toolbar",
  needs: ["project", "selection"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host);
    const draw = () => {
      const open = p.project, sc = open && !app.timelineSelection.overlay && sel.ids.includes(sel.focus) ? open.scenes.find((s) => s.id === sel.focus) : null;
      const selectedAudio = app.timelineSelection.audio;
      const lane = open && selectedAudio?.startsWith("t:") ? (open.audio_tracks || []).find((t) => t.id === selectedAudio.slice(2)) : null;
      const original = open && app.timelineSelection.audio?.startsWith("a:") ? open.scenes.find((s) => s.id === app.timelineSelection.audio.slice(2)) : null;
      const source = app.timelineSelection.audio ? original : sc;
      put(c.iconButton.toolbar({ icon: "audio", label: "Separate audio into its own track", disabled: !hasEmbeddedAudio(source, open),
          onClick: () => p.edit((pr) => separate(pr, source.id)) }).node,
        c.iconButton.toolbar({ icon: "trash", label: "Remove selected audio", tone: "danger", disabled: !lane && (!original || original.audio_volume === 0),
          onClick: () => { p.edit((pr) => removeSelectedAudio(pr, selectedAudio)); app.timelineSelection.audio = null; app.say("timeline.audio.select"); } }).node,
        c.chip.neutral({ label: app.timelineSelection.audio ? "Audio selected" : app.timelineSelection.overlay ? "Overlay selected" : sel.ids.length ? `${sel.ids.length} clip${sel.ids.length > 1 ? "s" : ""} selected` : "no clip selected" }).node);
    };
    draw();
    return app.on(draw);
  },
};
