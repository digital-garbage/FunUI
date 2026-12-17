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
      const lane = open && sc ? trackFor(open, sc.id) : null;
      put(c.iconButton.toolbar({ icon: "audio", label: "Separate audio into its own track", disabled: !(open && sc && hasEmbeddedAudio(sc, open)),
          onClick: () => p.edit((pr) => separate(pr, sel.focus)) }).node,
        c.iconButton.toolbar({ icon: "trash", label: "Remove separated audio track", tone: "danger", disabled: !lane,
          onClick: () => p.edit((pr) => removeTrack(pr, lane.id)) }).node,
        c.chip.neutral({ label: sel.ids.length ? `${sel.ids.length} clip${sel.ids.length > 1 ? "s" : ""} selected` : "no clip selected" }).node);
    };
    draw();
    return app.on(draw);
  },
};
