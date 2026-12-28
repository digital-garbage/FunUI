// Clip effects and seam transitions: the effects under "+ Add" on the timeline toolbar, the tags on a clip saying what is on it, and the
// original-sound volume of the picked video. The render reads clip.effects / video_transition / audio_volume.
import { composer as c } from "../../composer/composer.js";
import { applyEffect, applyTransition, clearTransition, effectNow, hasNext, tags } from "../../shell/clipfx.js";
import { shownVideo } from "../../shell/selection.js";
import { clipById, clipsOf } from "../../shell/clips.js";
import { names } from "../../shell/bin.js";
import { sceneNo } from "../../shell/scenes.js";

export default {
  id: "clipfx",
  mount: "timeline.toolbar",
  needs: ["project", "api", "selection"],
  modules: ["render"],
  setup({ host, app }) {
    const p = app.project;
    let library = null;
    const load = async () => (library ||= await app.api.renderLibrary());

    async function ask(kind) {       // kind: "effects" | "video_transitions"
      const sc = shownVideo(app);
      if (!sc) return c.toast.warn({ text: "Pick a video on Video 1 first." });
      let items;
      try { items = (await load())[kind] || []; } catch (err) { return c.toast.warn({ text: `The effects list could not be loaded: ${err.message}` }); }
      if (!items.length) return c.toast.warn({ text: "Nothing to offer: the list is empty." });
      const isFx = kind === "effects";
      // Opens with what the clip has: a transition keeps its length when another one is picked, and an effect shows its own value.
      const valueOf = (i) => (i.param ? (isFx ? effectNow(sc, i.id) : sc.video_transition && sc.transition_frames) || i.param.default : null);
      let item = (!isFx && items.find((i) => (i.type || i.id) === sc.video_transition)) || items[0], value = valueOf(item);
      const slot = c.region.stack({ gap: "sm" });
      const draw = () => slot.set([
        c.field.default({ label: isFx ? "Effect" : "Transition", hint: isFx && effectNow(sc, item.id) === true ? "This video has it now: Apply turns it off." : item.description, control: c.select.md({ label: isFx ? "Effect" : "Transition", value: item.id, options: items.map((i) => ({ value: i.id, label: i.name || i.id })),
          onChange: (v) => { item = items.find((i) => i.id === v); value = valueOf(item); draw(); } }) }),
        item.param ? c.field.default({ label: item.param.label, control: c.number.md({ label: item.param.label, value, min: item.param.min, max: item.param.max, step: item.param.step, onChange: (v) => { value = v; } }) }) : null,
      ].filter(Boolean));
      draw();
      const win = c.modal.generic({ title: isFx ? "Add effect" : "Add transition", subtitle: isFx ? "On the picked video." : "A blend from the picked video into the one right after it.", size: "sm", body: slot });
      win.setFooter({ actions: [c.button.sm({ label: "Cancel", tone: "ghost", onClick: () => win.close("cancel") }),
        c.button.sm({ label: "Apply", tone: "primary", onClick: () => {
          const ok = p.edit((pr) => { const s = clipById(pr, sc.id); return s && (isFx ? applyEffect(s, item.id, value) : applyTransition(s, item, value)); });
          if (!ok) return c.toast.warn({ text: "Could not apply that." });
          win.close("done");
        } })] });
    }

    const why = (ok, says) => (!shownVideo(app) ? "Pick a video on Video 1 first." : ok ? undefined : says);
    const change = (id, fn) => p.edit((pr) => { const s = clipById(pr, id); return s ? fn(s) : false; });
    const entry = { order: 20, items: () => { const sc = shownVideo(app); return [
      { id: "fx", label: "Effect…", disabled: !sc, title: why(true), run: () => ask("effects") }, { id: "tr", label: "Transition…", disabled: !sc || !hasNext(p.project, sc), title: why(sc && hasNext(p.project, sc), "No video comes right after this one to blend into."), run: () => ask("video_transitions") },
      { id: "fx-off", label: "Remove effects", danger: true, disabled: !sc || !Object.keys(sc.effects || {}).length, title: why(sc && Object.keys(sc.effects || {}).length, "This video has no effects."),
        run: () => change(sc.id, (s) => applyEffect(s, "reset")) },
      { id: "tr-off", label: "Remove transition", danger: true, disabled: !sc || !sc.video_transition, title: why(sc && sc.video_transition, "This video has no transition."),
        run: () => change(sc.id, clearTransition) }]; } };
    app.addMenu.push(entry);           // listed under the timeline's "＋ Add"

    const tagsOf = (sc) => tags(sc, p.project);
    app.clipTags.push(tagsOf);
    // The picked video's own rows, under those of the scene that made it (`video`: also shown for one that no scene made).
    const from = (k) => { const no = k.scene_id ? sceneNo(p.project, k.scene_id) : 0; return k.media_ref ? names.get(k.media_ref) || "a file of the media bin" : no ? `Scene ${no}` : "a scene that was removed"; };
    const section = { video: true, key: (_sc, open) => { const k = shownVideo(app); return k ? JSON.stringify([k.id, k.audio_volume, k.excluded, k.dur_sec, k.start_sec, from(k), clipsOf(open).indexOf(k)]) : ""; }, rows: (_sc, open) => {
      const k = shownVideo(app);
      if (!k) return [];
      const set = (key) => (v) => p.edit((pr) => { const x = clipById(pr, k.id); if (!x || x[key] === v) return false; x[key] = v; return true; });
      return [c.inset.group({ label: `Video ${clipsOf(open).indexOf(k) + 1} on the timeline`, rows: [
        c.field.default({ label: "Comes from", hint: "Changing or removing the scene does not change this video. Only a new video made for its place does.", control: c.text.sm({ text: from(k) }) }),
        c.hint.default({ text: `Plays ${k.dur_sec.toFixed(2)} s, from ${k.start_sec.toFixed(2)} s on.` }),
        c.field.default({ label: "Original sound volume", hint: k.audio_volume === 0 ? "Silent. Raise it to hear this video's own sound. Leave it at 0 while that sound is on an audio track, or it plays twice." : "How loud this video's own sound is in the render.",
          control: c.slider.readout({ label: "Original sound volume", value: k.audio_volume != null ? k.audio_volume : 1, min: 0, max: 1, step: 0.05, precision: 2, onCommit: set("audio_volume") }) }),
        c.checkboxRow.default({ label: "Exclude from the render", hint: "Render leaves this video out and closes its place.", checked: Boolean(k.excluded), onChange: set("excluded") })] })];
    } };
    app.sceneSections.push(section);
    return () => {
      for (const [list, x] of [[app.clipTags, tagsOf], [app.sceneSections, section]]) { const i = list.indexOf(x); if (i >= 0) list.splice(i, 1); }
      const k = app.addMenu.indexOf(entry); if (k >= 0) app.addMenu.splice(k, 1);
    };
  },
};
