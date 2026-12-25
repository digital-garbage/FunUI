// Composer: the floating "prompt craft" window. Opens from the timeline header; its tabs are the ones v4 had.
import { composer as c } from "../../composer/composer.js";
import { applyStory, applyUnsplitStory, clash, clearStory, joinStory, shownStory } from "../../shell/story.js";
import { shortcuts } from "./shortcuts.js";
import { cuts } from "./cuts.js";
import { enhance } from "./enhance.js";
import { chat, chatHook, pickUpChat } from "./chat.js";
import { files } from "./files.js";
import { pickShortcut, variablesPanel } from "./storytools.js";

const TABS = [{ value: "story", label: "Global prompt" }, { value: "shortcuts", label: "Shortcuts" }, { value: "cuts", label: "Cuts" }, { value: "enhance", label: "Enhance" }, { value: "chat", label: "Chat" }, { value: "files", label: "Files" }];

// The box follows the scenes; typing in it rewrites them (after a short pause, or when focus leaves).
export const story = (app, own) => {
  const p = app.project;
  let shown = null, words = null, timer = 0, typedFor = null, asked = 0, inFlight = Promise.resolve(), closed = false;
  const box = c.textarea.md({ label: "Global prompt", rows: 14, fill: true, disabled: true, onInput: (v) => { if (!words) return; clearTimeout(timer); typedFor = p.project && p.project.id; timer = setTimeout(() => { timer = 0; apply(v); }, 700); }, onCommit: (v) => { clearTimeout(timer); timer = 0; apply(v); } });
  const area = box.node, warn = c.hint.busy({ text: "Loading cut words…" });
  const retry = c.button.sm({ label: "Retry loading cut words", tone: "ghost", onClick: () => loadWords() });
  retry.node.hidden = true;
  const shortcut = c.button.sm({ label: "+ Add shortcut", tone: "ghost", disabled: true, title: "Insert a shortcut trigger: browse the library", onClick: async () => {
    const trigger = await pickShortcut(app);
    if (!trigger || closed) return;
    area.focus(); area.setRangeText(`${area.selectionStart && !/\s$/.test(area.value.slice(0, area.selectionStart)) ? " " : ""}${trigger} `, area.selectionStart, area.selectionEnd, "end");
    area.dispatchEvent(new Event("input", { bubbles: true }));
  } });
  // Text typed in one project is never split into another one that was opened (by keyboard, with no blur) before the pause ran out.
  function apply(text) { if (typedFor && p.project && p.project.id !== typedFor) { typedFor = null; sync(); return inFlight; } typedFor = null; return (inFlight = split(text)); }
  async function split(text) {
    if (!p.project || !words) return;
    if (!words.length) {
      p.edit((pr) => applyUnsplitStory(pr, text));
      shown = shownStory(p.project);
      return;
    }
    const mine = ++asked, pid = p.project.id;
    if (!text.trim()) {
      const seen = [];
      let n = 0;
      p.edit((pr) => (n = clearStory(pr, shown, seen)) > 0);
      if (seen.length) shown = seen;
      if (n > 1) c.toast.info({ text: `The prompts of ${n} scenes are empty now. The scenes stay on the timeline, and Undo brings the words back.` });
      return;
    }
    try {
      const { scenes } = await app.api.storySplit(text);
      if (mine !== asked || !p.project || p.project.id !== pid) return;     // typed more meanwhile, or another project opened: not for this one
      const seen = [];
      p.edit((pr) => applyStory(pr, scenes, shown, seen));
      if (seen.length) shown = seen;                // what the box says, which may be older than the plan when another window changed it
    } catch (err) { c.toast.warn({ text: `Could not split the global prompt: ${err.message}` }); }
  }
  async function loadWords() {
    retry.node.hidden = true;
    warn.setText("Loading cut words…");
    try {
      const { markers } = await app.api.storyMarkers();
      if (closed) return;
      if (!Array.isArray(markers)) throw new Error("The server did not return the cut words.");
      words = markers;
      area.disabled = false;
      shortcut.setDisabled(false);
      sync();
    } catch (err) {
      if (closed) return;
      warn.setText(`Could not load cut words: ${err.message}`);
      retry.node.hidden = false;
    }
  }
  loadWords();
  function sync() {
    if (!words) return;
    warn.setText(p.project && clash(p.project, words) ? `A scene's own text contains a cut word (${words.join(", ")}), so the global prompt shows it as two scenes. Remove the word from that scene.` : words.length ? `Write ${words[0]} between two parts to start a new scene there. The word can be changed in the Cuts tab.` : "No cut word is set, so this text is one scene. Add a cut word in the Cuts tab to write several scenes here.");
    if (!p.project || app.dom.focusOn(area) || timer) return;           // never rewrite the box while it is being typed in
    const next = joinStory(p.project, words[0] || "");
    if (area.value !== next) box.setValue(next);
    shown = shownStory(p.project);
  }
  own(app.on(sync));
  // Generate runs what the box shows: text still waiting for its pause, or still being split, lands first.
  const flush = async () => { if (timer) { clearTimeout(timer); timer = 0; apply(area.value); } await inFlight; };
  app.beforeRun.push(flush);
  own(() => { closed = true; flush().finally(() => app.beforeRun.splice(app.beforeRun.indexOf(flush) >>> 0, 1)); });     // closed mid-edit: still waited for
  sync();
  return c.region.stack({ gap: "sm", fill: true, children: [
    c.toolbar.default({ items: [c.label.section({ text: "Global prompt" })], trailing: [shortcut] }),
    box, warn, retry,
    c.collapsible.default({ label: "Variables", body: variablesPanel(app, own) }),
  ] });
};


// Tabs whose backend module may be missing.
const TAB_MODULE = { enhance: "conditioning_prompt_enhancer", chat: "conditioning_prompt_enhancer" };

const sheets = { story, shortcuts, cuts,
  enhance, chat, files };

export default {
  id: "composer",
  mount: "timeline.status",
  needs: ["project", "api", "pipeline", "dom"],
  setup({ host, app }) {
    let win = null, owned = [];
    const cleanup = () => { owned.forEach((f) => f()); owned = []; };
    const open = () => {
      if (win) return;
      const body = c.region.stack({ gap: "sm", fill: true });
      const show = (tab) => { cleanup(); body.set([c.tabs.folder({ label: "Composer", tabs: TABS.filter((t) => !TAB_MODULE[t.value] || !app.hasModule || app.hasModule(TAB_MODULE[t.value])), value: tab, onChange: show }), c.region.stack({ scroll: true, gap: "sm", children: [sheets[tab](app, (off) => owned.push(off))] })]); };      // the tabs stay put while the sheet under them scrolls
      show("story");
      win = c.floating.window({ id: "composer", title: "Composer", subtitle: "prompt craft", body, width: 480, height: 560, x: 320, y: 90, origin: () => button.node,
        onClose: () => { cleanup(); win = null; } });
    };
    const button = c.button.sm({ icon: "pencil", label: "Composer", tone: "neutral", title: "Composer: write the whole global prompt, with variables and shortcuts", onClick: () => (win ? win.close() : open()) });
    // The row reads: the status and the current task first, then the buttons: Helper, Sampler, Composer last at the right edge, whichever feature added its button later.
    const settle = () => {
      const tail = [...["helper", "sampler"].map((row) => host.querySelector(`[data-row="${row}"]`)).filter(Boolean), button.node];
      if (!tail.every((n, i) => host.children[host.children.length - tail.length + i] === n)) host.append(...tail);
    };
    settle();
    const keepLast = typeof MutationObserver === "function" ? new MutationObserver(settle) : null;
    if (keepLast) keepLast.observe(host, { childList: true });
    app.inputHooks.push(chatHook);          // last, so a setup that failed above leaves nothing behind
    // A run that summarised the conversation says so, whether or not the Composer is open.
    let phase = null, told = new Set();
    const offRun = app.generate && app.generate.subscribe ? app.generate.subscribe((st) => {
      const was = phase; phase = st && st.phase;
      if (was && was !== phase && (phase === "done" || phase === "failed") && app.hasModule && app.hasModule("conditioning_prompt_enhancer"))
        Promise.resolve().then(() => app.api.enhancerRuns()).then((r) => {
          const hit = (r.runs || []).filter((x) => x.compacted && !told.has(x.prompt_id));
          hit.forEach((x) => told.add(x.prompt_id));
          if (hit.length) c.toast.warn({ text: "The conversation was getting long: the earlier turns were summarised for the enhancer." });
        }).catch(() => {});
    }) : () => {};
    const pickUp = () => { if (!app.hasModule || app.hasModule(TAB_MODULE.chat)) pickUpChat(app); };          // an answer that was being written when the page was loaded again
    const offChat = app.on((what) => { if (what === "open" || what === "backend") pickUp(); });
    pickUp();
    return () => { offRun(); offChat(); if (keepLast) keepLast.disconnect(); cleanup(); app.inputHooks.splice(app.inputHooks.indexOf(chatHook) >>> 0, 1); };
  },
};
