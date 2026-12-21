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
  let readSelection = () => {};
  let cleanup = () => {};
  const draft = { ...target };
  if (reason !== "extra") {
    const { text, note } = await highlightText(scene, app);
    if (note) children.push(c.hint.default({ text: note }));
    const box = c.textarea.md({ label: "Missing words", rows: 6, value: text });
    box.node.readOnly = true;
    const remember = () => {
      const selected = box.value.slice(box.node.selectionStart, box.node.selectionEnd).trim();
      if (!selected) return;
      draft.words = selected.slice(0, 4096);
      delete draft.positions;
      const tokens = [...box.value.matchAll(/\p{L}+/gu)];
      const positions = {};
      for (const token of tokens) {
        if (token.index < box.node.selectionStart || token.index + token[0].length > box.node.selectionEnd) continue;
        const word = token[0].toLowerCase();
        const same = tokens.filter((t) => t[0].toLowerCase() === word);
        if (same.length > 1) positions[word] = [same.indexOf(token), same.length];
      }
      if (Object.keys(positions).length) draft.positions = positions;
    };
    box.node.addEventListener("select", remember);
    box.node.addEventListener("blur", remember);
    readSelection = remember;
    children.push(c.hint.default({ text: "Highlight the missing words. Up to 16 words can be marked." }), box);
  }
  if (reason !== "missing") {
    const view = c.viewer.media({ src: viewUrl(scene.render.media), kind: "video", controls: false });
    view.setLook({ fit: "contain" });
    const video = view.element;
    view.node.style.blockSize = "min(32vh, 280px)";
    video.playsInline = true;
    video.disablePictureInPicture = true;
    video.style.pointerEvents = "none";
    const status = c.hint.default({ text: "Click an unwanted area to pause and mark it across the clip." });
    const play = c.button.sm({ label: "Play", onClick: () => {
      if (video.paused) video.play().catch(() => c.toast.warn({ text: "Could not play this clip." }));
      else video.pause();
    } });
    const seek = c.slider.sm({ label: "Seek video", step: .01, onChange: (seconds) => {
      video.pause();
      if (video.readyState) video.currentTime = seconds;
    } });
    seek.node.style.flex = "1";
    const clock = c.hint.default({ text: "0.00 s" });
    video.addEventListener("play", () => play.setLabel("Pause"));
    video.addEventListener("pause", () => play.setLabel("Play"));
    video.addEventListener("timeupdate", () => {
      seek.setValue(video.currentTime);
      clock.node.textContent = video.currentTime.toFixed(2) + " s";
    });

    // Keep the hit surface above the video and inside the letterboxed picture.
    const surface = c.region.stack({ children: [] }).node;
    const marker = c.region.stack({ children: [] }).node;
    view.node.style.position = "relative";
    Object.assign(surface.style, { position: "absolute", cursor: "crosshair", display: "none" });
    Object.assign(marker.style, { position: "absolute", width: "25%", height: "25%", pointerEvents: "none",
      boxShadow: "inset 0 0 0 2px white, inset 0 0 0 3px #0009", background: "#ffffff24" });
    surface.append(marker);
    view.node.append(surface);
    const paint = () => {
      if (!video.videoWidth || !video.videoHeight) return;
      const rect = video.getBoundingClientRect(), parent = view.node.getBoundingClientRect();
      const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
      const w = video.videoWidth * scale, h = video.videoHeight * scale;
      Object.assign(surface.style, { display: "block", width: w + "px", height: h + "px",
        left: rect.left - parent.left + (rect.width - w) / 2 + "px",
        top: rect.top - parent.top + (rect.height - h) / 2 + "px" });
      marker.style.display = draft.cell == null ? "none" : "block";
      if (draft.cell != null) {
        marker.style.left = (draft.cell % 4) * 25 + "%";
        marker.style.top = Math.floor(draft.cell / 4) * 25 + "%";
      }
    };
    const resize = typeof ResizeObserver === "function" ? new ResizeObserver(paint) : null;
    resize?.observe(video);
    cleanup = () => resize?.disconnect();
    video.addEventListener("loadedmetadata", () => {
      seek.setMax(video.duration);
      video.currentTime = scene.render.inSec || 0;
      paint();
    });
    surface.addEventListener("click", (event) => {
      const cell = cellAt(video, event.clientX, event.clientY);
      if (cell === null) return;
      video.pause();
      draft.cell = cell;
      paint();
      status.node.textContent = "Marked row " + (1 + Math.floor(cell / 4)) + ", column " + (1 + cell % 4) + " of 4 × 4.";
    });
    children.push(status, view, c.toolbar.default({ label: "Playback", items: [play, seek, clock] }));
  }
  const win = c.modal.generic({ title: "Mark details", onClose: () => cleanup(), size: "md", body: c.region.stack({ gap: "sm", children }),
    actions: [
      c.button.sm({ label: "Cancel", onClick: () => win.close(null) }),
      c.button.sm({ label: "Clear marks", onClick: () => { delete target.words; delete target.positions; delete target.cell; target.clear = true; win.close(null); } }),
      c.button.sm({ label: "Use marks", tone: "primary", onClick: () => { readSelection(); delete target.positions; Object.assign(target, draft); win.close(null); } }),
    ] });
}
