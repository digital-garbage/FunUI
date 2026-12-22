// Cuts: the words that cut a story into scenes. The first is the one written between scenes.
import { composer as c } from "../../composer/composer.js";
import { loadState } from "../../shell/load_state.js";

export function cuts(app, own = () => {}) {
  const page = c.region.stack({ gap: "sm" });
  let words = "";
  let kept = "";
  const save = async () => {
    if (words === kept) return;
    try {
      const r = await app.api.saveStoryMarkers(words.split("\n").map((w) => w.trim()).filter(Boolean));
      words = kept = r.markers.join("\n");
      c.toast.good({ text: "Cut words saved." });
      if (page.node.isConnected && !app.dom.typingIn(page.node)) draw();
    } catch (err) { c.toast.warn({ text: err.message }); }
  };
  const draw = () => page.set([
    c.label.section({ text: "Cut words" }),
    c.textarea.md({ label: "Cut words", rows: 5, value: words, onInput: (v) => { words = v; }, onCommit: save }),
    c.hint.default({ text: "Optional, one per line. Saved on leaving the box. A cut word in the Global prompt starts a new scene. With no cut words, the prompt is not split and edits the first scene. Other scenes stay unchanged." }),
  ]);
  page.set([loadState("Loading cut words from the backend…")]);
  app.api.storyMarkers().then((r) => { words = kept = (r.markers || []).join("\n"); draw(); }).catch((err) => page.set([c.banner.warn({ text: `Could not load the cut words: ${err.message}` })]));
  own(() => { save(); });          // the window or the tab is closed while the box still has the cursor
  return page;
}
