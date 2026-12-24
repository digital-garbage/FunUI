// Clip effects and seam transitions: the effects under "+ Add" on the timeline toolbar, the tags on a clip saying what is on it, and the
// original-sound volume under the scene's fields. The render reads scene.effects / video_transition / audio_volume.
import { composer as c } from "../../composer/composer.js";
import { applyEffect, applyTransition, clearTransition, hasNext, tags } from "../../shell/clipfx.js";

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
      const sc = p.selected;
      if (!sc) return c.toast.warn({ text: "Pick a clip first." });
      let items;
      try { items = (await load())[kind] || []; } catch (err) { return c.toast.warn({ text: `The effects list could not be loaded: ${err.message}` }); }
      if (!items.length) return c.toast.warn({ text: "Nothing to offer: the list is empty." });
      const isFx = kind === "effects";
      let item = items[0], value = item.param ? item.param.default : null;
      const slot = c.region.stack({ gap: "sm" });
      const draw = () => slot.set([
        c.field.default({ label: isFx ? "Effect" : "Transition", hint: item.description, control: c.select.md({ label: isFx ? "Effect" : "Transition", value: item.id, options: items.map((i) => ({ value: i.id, label: i.name || i.id })),
          onChange: (v) => { item = items.find((i) => i.id === v); value = item.param ? item.param.default : null; draw(); } }) }),
        item.param ? c.field.default({ label: item.param.label, control: c.number.md({ label: item.param.label, value, min: item.param.min, max: item.param.max, step: item.param.step, onChange: (v) => { value = v; } }) }) : null,
      ].filter(Boolean));
      draw();
      const win = c.modal.generic({ title: isFx ? "Add effect" : "Add transition", subtitle: isFx ? "On the picked clip." : "A blend on the picked clip's outgoing edge.", size: "sm", body: slot });
      win.setFooter({ actions: [c.button.sm({ label: "Cancel", tone: "ghost", onClick: () => win.close("cancel") }),
        c.button.sm({ label: "Apply", tone: "primary", onClick: () => {
          const ok = p.edit((pr) => { const s = pr.scenes.find((x) => x.id === sc.id); return s && (isFx ? applyEffect(s, item.id, value) : applyTransition(s, item, value)); });
          if (!ok) return c.toast.warn({ text: "Could not apply that." });
          win.close("done");
        } })] });
    }

    const why = (ok, says) => (!p.selected ? "Pick a clip first." : ok ? undefined : says);
    const entry = { order: 20, items: () => [
      { id: "fx", label: "Effect…", disabled: !p.selected, title: why(true), run: () => ask("effects") }, { id: "tr", label: "Transition…", disabled: !p.selected || !hasNext(p.project, p.selected), title: why(p.selected && hasNext(p.project, p.selected), "No clip comes after this one to blend into."), run: () => ask("video_transitions") },
      { id: "fx-off", label: "Remove effects", danger: true, disabled: !p.selected || !Object.keys(p.selected.effects || {}).length, title: why(Object.keys((p.selected || {}).effects || {}).length, "This clip has no effects."),
        run: () => p.edit((pr) => { const s = pr.scenes.find((x) => x.id === p.selectedId); if (!s) return false; applyEffect(s, "reset"); return true; }) },
      { id: "tr-off", label: "Remove transition", danger: true, disabled: !p.selected || !p.selected.video_transition, title: why((p.selected || {}).video_transition, "This clip has no transition."),
        run: () => p.edit((pr) => { const s = pr.scenes.find((x) => x.id === p.selectedId); return s && clearTransition(s); }) }] };
    app.addMenu.push(entry);           // listed under the timeline's "＋ Add"

    const tagsOf = (sc) => tags(sc, p.project);
    app.clipTags.push(tagsOf);
    const section = { key: (sc) => `${sc.audio_volume}|${sc.audio_separated}`, rows: (sc) => [
      c.label.section({ text: "Sound" }),
      c.card.default({ children: [c.field.default({ label: "Original sound volume", hint: sc.audio_separated ? "This clip's sound is on its own audio track: set the volume there." : sc.audio_volume === 0 ? "Silent. Raise it to hear this clip's own sound. Leave it at 0 while that sound is on an audio track, or it plays twice." : "How loud this clip's own sound is in the render.",
        control: c.slider.readout({ label: "Original sound volume", value: sc.audio_volume != null ? sc.audio_volume : 1, min: 0, max: 1, step: 0.05, precision: 2, disabled: Boolean(sc.audio_separated), onCommit: (v) => p.setScene(sc.id, "audio_volume", v) }) })] })] };
    app.sceneSections.push(section);
    return () => {
      for (const [list, x] of [[app.clipTags, tagsOf], [app.sceneSections, section]]) { const i = list.indexOf(x); if (i >= 0) list.splice(i, 1); }
      const k = app.addMenu.indexOf(entry); if (k >= 0) app.addMenu.splice(k, 1);
    };
  },
};
