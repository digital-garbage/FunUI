// "Use these settings": a video FunUI generated holds how it was made; this puts that back into the pipeline and a scene.
// Offered on the videos of the timeline, on takes, and on files in the media bin.
import { composer as c } from "../../composer/composer.js";
import { keepsRecipe, putRecipe } from "./words.js";
import { textsBefore } from "../generate/inputs.js";

const LABEL = "Use these settings";
const holds = (name) => /\.(mp4|png)$/i.test(name || "");

export default {
  id: "recipe",
  mount: "menubar.menus",
  needs: ["project", "pipeline", "api", "selection"],
  setup({ app }) {
    const p = app.project;
    let busy = false;
    const warn = (text) => c.toast.warn({ text });

    async function use(file, sceneId) {
      if (busy || !p.project) return;
      busy = true;
      const pid = p.project.id;
      try {
        await app.pipeline.settled();                      // an edit still on its way is part of what these settings go over
        const snap = app.pipeline.snapshot();
        const answer = await app.api.recipe(file, snap ? snap.slots : []);
        if (!p.project || p.project.id !== pid) return;
        if (app.pipelineOwned && !app.pipelineOwned()) return warn((app.pipelineWhy && app.pipelineWhy()) || "This project's pipeline is not loaded yet. Try again in a moment.");
        let done;
        p.edit((pr) => (done = putRecipe(pr, sceneId, answer.project, (sc, x) => textsBefore(app, sc, x))));
        // The seed of the video is used as long as none is drawn anew. That switch is a preference, taken back with the pipeline.
        const fixed = Number.isInteger(answer.project.seed), was = p.pref("random_seed", true), history = app.pipelineHistory;
        const put = () => { if (fixed) p.setPref("random_seed", false); return app.pipeline.restore({ ...(snap || {}), slots: answer.slots }); };
        const r = await (history ? history.together(put, fixed && was !== false ? { changes: [{ label: "New seed every Generate", was, now: false }], undo: () => p.setPref("random_seed", was) } : null) : put());
        if (r && r.refused && r.refused.length) { p.undo(); if (fixed) p.setPref("random_seed", was); return warn(`The settings could not be used: ${r.refused[0]}`); }
        app.selection.pick(done.scene.id);
        const no = p.scenes.findIndex((s) => s.id === done.scene.id) + 1, given = Object.values(answer.project.pictures || {}).reduce((a, b) => a + b, 0);
        const own = done.scene.first_frame || done.scene.last_frame || (done.scene.guide_frames || []).length || (done.scene.references || []).length;
        const step = history && history.last(), text = done.scene.text;
        const back = c.button.sm({ label: "Undo", title: "Takes back the scene, the pipeline and the seed", onClick: async () => {
          const sc = p.project && p.project.id === pid && p.project.scenes.find((s) => s.id === done.scene.id);
          if (!sc || sc.text !== text || (step && history.last() !== step)) return warn("Something was changed since. Use Undo in the Edit menu for the scene, and in Settings ▸ Models & Pipeline for the settings.");
          note.remove?.(); p.undo();
          const why = step ? await history.undo() : "";
          if (why) warn(why);
        } });
        const note = c.toast.good({ duration: 15000, action: back, text: `Scene ${no} has the prompt of this video, and the pipeline its settings.${fixed ? " The seed is fixed too: switch “New seed every Generate” on for other results." : ""}` });
        if (answer.missing.length) warn(`The backend does not have: ${answer.missing.join(", ")}. Add ${answer.missing.length === 1 ? "it" : "them"}, or pick another file in Settings ▸ Models & Pipeline.`);
        if (given && !own) warn(`This video was made with ${given} picture${given === 1 ? "" : "s, clips or sounds"} of yours, which its file does not hold. Pick ${given === 1 ? "it" : "them"} again for Scene ${no}.`);
        if (done.postfixOff) warn("The project's postfix is off now: this video was made without it.");
      } catch (err) { warn(err.message); } finally { busy = false; }
    }

    const onVideo = ({ media, media_ref: bin, sceneId }) => (media ? holds(media.filename) : bin) ? [{ id: "recipe", label: LABEL, run: () => use(media || { media_id: bin }, sceneId) }] : [];
    const inBin = (it, item) => (item && item.kind !== "audio" && holds(item.filename || item.name) ? [{ id: "recipe", label: LABEL, run: () => use({ media_id: it.id }, null) }] : []);
    app.videoMenu.push(onVideo);
    app.mediaMenu.push(inBin);
    app.editorSettings.push(() => c.region.stack({ gap: "sm", children: [
      c.label.section({ text: "Generated videos" }),
      c.toggle.default({ label: "Settings inside videos",
        hint: "Each generated video keeps its prompt, models and settings in its file, for “Use these settings” in its right-click menu. Whoever gets the file can read them. A Render never has them.",
        checked: keepsRecipe(p.project), onChange: (on) => p.setPref("video_recipe", on) }),
    ] }));
    return () => { for (const [list, x] of [[app.videoMenu, onVideo], [app.mediaMenu, inBin]]) { const i = list.indexOf(x); if (i >= 0) list.splice(i, 1); } };
  },
};
