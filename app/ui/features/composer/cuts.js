// Cuts: the words that cut a story into scenes. The first is the one written between scenes.
import { composer as c } from "../../composer/composer.js";
import { loadState } from "../../shell/load_state.js";

export function cuts(app) {
  const page = c.region.stack({ gap: "sm" });
  let words = "";
  const save = async () => {
    try {
      const r = await app.api.saveStoryMarkers(words.split("\n").map((w) => w.trim()).filter(Boolean));
      words = r.markers.join("\n");
      c.toast.good({ text: "Cut words saved." });
      draw();
    } catch (err) { c.toast.warn({ text: err.message }); }
  };
  const draw = () => page.set([
    c.label.section({ text: "Cut words" }),
    c.textarea.md({ label: "Cut words", rows: 5, value: words, onInput: (v) => { words = v; } }),
    c.hint.default({ text: "Optional, one per line. A cut word in the Global prompt starts a new scene. With no cut words, the prompt is not split and edits the first scene. Other scenes stay unchanged." }),
    c.button.sm({ label: "Save", tone: "primary", onClick: save }),
  ]);
  page.set([loadState("Loading cut words from the backend…")]);
  app.api.storyMarkers().then((r) => { words = (r.markers || []).join("\n"); draw(); }).catch((err) => page.set([c.banner.warn({ text: `Could not load the cut words: ${err.message}` })]));
  return page;
}
