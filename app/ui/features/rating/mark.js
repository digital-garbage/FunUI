import { composer as c } from "../../composer/composer.js";
import { viewUrl } from "../../shell/run.js";

export function cellAt(video, x, y) {
  const rect = video.getBoundingClientRect();
  const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
  const axis = (v, box, size) => Math.floor(4 * ((v - box / 2) / (size * scale) + .5));
  const col = axis(x - rect.left, rect.width, video.videoWidth);
  const row = axis(y - rect.top, rect.height, video.videoHeight);
  return col >= 0 && col < 4 && row >= 0 && row < 4 ? row * 4 + col : null;
}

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
  const draft = { ...target };
  if (reason !== "extra") {
    const { text, note } = await highlightText(scene, app);
    if (note) children.push(c.hint.default({ text: note }));
    const box = c.textarea.md({ label: "Missing words", rows: 6, value: text });
    box.node.readOnly = true;
    box.node.addEventListener("select", () => {
      draft.words = box.value.slice(box.node.selectionStart, box.node.selectionEnd).slice(0, 4096);
    });
    children.push(c.hint.default({ text: "Highlight the missing words. Up to 16 words can be marked." }), box);
  }
  if (reason !== "missing") {
    const view = c.viewer.media({ src: viewUrl(scene.render.media), kind: "video", controls: true });
    view.setLook({ fit: "contain" });
    const video = view.element;
    view.node.style.blockSize = "min(32vh, 280px)";
    const status = c.hint.default({ text: "Pause and click the unwanted area. The region applies across the clip." });
    video.addEventListener("loadedmetadata", () => { video.currentTime = scene.render.inSec || 0; });
    video.addEventListener("click", (event) => {
      const cell = cellAt(video, event.clientX, event.clientY);
      if (cell === null) return;
      event.preventDefault();
      video.pause();
      draft.cell = cell;
      status.node.textContent = "Marked row " + (1 + Math.floor(cell / 4)) + ", column " + (1 + cell % 4) + " of 4 × 4.";
    });
    children.push(status, view);
  }
  const win = c.modal.generic({ title: "Mark details", size: "md", body: c.region.stack({ gap: "sm", children }),
    actions: [
      c.button.sm({ label: "Cancel", onClick: () => win.close(null) }),
      c.button.sm({ label: "Clear marks", onClick: () => { delete target.words; delete target.cell; win.close(null); } }),
      c.button.sm({ label: "Use marks", tone: "primary", onClick: () => { Object.assign(target, draft); win.close(null); } }),
    ] });
}
