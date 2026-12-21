import { composer as c } from "../../composer/composer.js";
import { viewUrl } from "../../shell/run.js";

const MAX_WORDS = 16;

export async function highlightText(scene, app) {
  if (typeof scene.render.expandedText === "string") return { text: scene.render.expandedText };
  const typed = scene.render.text ?? scene.root.text ?? "";
  const { anchorOf } = await import("../../shell/scenes.js");
  const { shotNumbers, splitTimed } = await import("../generate/inputs.js");
  const project = app.project.project;
  try {
    const prefix = (app.promptPrefix || []).flatMap((fn) => fn(scene.root, project));
    const result = await app.api.expandPrompt({
      text: splitTimed(typed).text,
      anchor: [...prefix, anchorOf(scene.root, project)].filter((x) => x && String(x).trim()).join(" "),
      postfix: project.postfix, postfix_enabled: project.postfix_enabled,
      variables: project.variables, shot_numbers: shotNumbers(project),
    });
    if (typeof result?.text === "string") {
      return { text: result.text, note: "Rebuilt with current settings. Random choices may differ from this take." };
    }
  } catch { /* Original text remains selectable if expansion is unavailable. */ }
  return { text: typed, note: "Expansion unavailable. Showing the original wording." };
}

export async function mark(scene, target, reason, app) {
  const children = [];
  let readSelection = () => {};
  let cleanup = () => {};
  const draft = { ...target };
  if (reason !== "extra") {
    const { text, note } = await highlightText(scene, app);
    if (note) children.push(c.hint.default({ text: note }));
    const box = c.textarea.md({ label: "Missing words", rows: 6, value: text });
    box.node.readOnly = true;
    const marked = c.hint.default({ text: "" });
    const show = () => marked.setText(draft.words ? `Marked: ${draft.words.split(" ").join(", ")}` : "Nothing is marked yet.");
    let selected = false;                              // something was highlighted since the window opened
    const remember = () => {
      const from = box.node.selectionStart, to = box.node.selectionEnd;
      const tokens = [...box.value.matchAll(/\p{L}+/gu)];
      // A partly selected word counts as the whole word: steering knows only whole ones.
      let picked = from === to ? [] : tokens.filter((t) => t.index < to && t.index + t[0].length > from);
      if (!picked.length) {
        // The highlight was clicked away: its words go too. Marks made earlier stay until something else is highlighted.
        if (selected) { selected = false; delete draft.words; delete draft.positions; Object.assign(draft, target.words ? { words: target.words } : {}, target.positions ? { positions: target.positions } : {}); show(); }
        return;
      }
      selected = true;
      const kept = [...new Set(picked.map((t) => t[0].toLowerCase()))].slice(0, MAX_WORDS);
      const over = picked.some((t) => !kept.includes(t[0].toLowerCase()));
      picked = picked.filter((t) => kept.includes(t[0].toLowerCase()));
      draft.words = picked.map((t) => t[0]).join(" ").slice(0, 4096);
      delete draft.positions;
      const positions = {};
      for (const word of new Set(picked.map((t) => t[0].toLowerCase()))) {
        const same = tokens.filter((t) => t[0].toLowerCase() === word);
        if (same.length === 1) continue;
        const at = picked.filter((t) => t[0].toLowerCase() === word).map((t) => same.indexOf(t));
        positions[word] = [at.length === 1 ? at[0] : at, same.length];
      }
      if (Object.keys(positions).length) draft.positions = positions;
      show();
      if (over) marked.setText(`${marked.node.textContent} (only the first ${MAX_WORDS} words count)`);
    };
    box.node.addEventListener("select", remember);
    box.node.addEventListener("blur", remember);
    box.node.addEventListener("mouseup", () => setTimeout(remember, 0));       // the browser drops the old highlight after the button is up
    show();
    readSelection = remember;
    children.push(c.hint.default({ text: "Highlight the missing words. Up to 16 words can be marked." }), box, marked);
  }
  if (reason !== "missing") {
    const view = c.viewer.media({ src: viewUrl(scene.render.media), kind: "video", controls: false, short: true });
    view.setLook({ fit: "contain" });
    const video = view.element;
    video.playsInline = true;
    video.disablePictureInPicture = true;
    const status = c.hint.default({ text: "Click an unwanted area to pause and mark it across the clip." });
    const play = c.button.sm({ label: "Play", onClick: () => {
      if (video.paused) video.play().catch(() => c.toast.warn({ text: "Could not play this clip." }));
      else video.pause();
    } });
    const seek = c.slider.sm({ label: "Seek video", step: .01, onChange: (seconds) => {
      video.pause();
      if (video.readyState) video.currentTime = seconds;
    } });
    const clock = c.hint.default({ text: "0.00 s" });
    video.addEventListener("play", () => play.setLabel("Pause"));
    video.addEventListener("pause", () => play.setLabel("Play"));
    video.addEventListener("timeupdate", () => {
      seek.setValue(video.currentTime);
      clock.node.textContent = video.currentTime.toFixed(2) + " s";
    });

    video.addEventListener("loadedmetadata", () => {
      seek.setMax(video.duration);
      video.currentTime = scene.render.inSec || 0;
    });
    cleanup = view.pickCells({ value: draft.cell ?? null, onPick: (cell) => {
      video.pause();
      draft.cell = cell;
      status.node.textContent = "Marked row " + (1 + Math.floor(cell / 4)) + ", column " + (1 + cell % 4) + " of 4 × 4.";
    } });
    children.push(status, view, c.toolbar.default({ label: "Playback", items: [play, seek, clock] }));
  }
  const win = c.modal.generic({ title: "Mark details", onClose: () => cleanup(), size: "md", body: c.region.stack({ gap: "sm", children }),
    actions: [
      c.button.sm({ label: "Cancel", onClick: () => win.close(null) }),
      c.button.sm({ label: "Clear marks", onClick: () => { delete target.words; delete target.positions; delete target.cell; target.clear = true; win.close(null); } }),
      c.button.sm({ label: "Use marks", tone: "primary", onClick: () => { readSelection(); delete target.words; delete target.positions; Object.assign(target, draft); win.close(null); } }),
    ] });
}
