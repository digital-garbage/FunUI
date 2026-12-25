// The page, as a service. A feature never names `document` or `window`: it asks `app.dom`.
// Only this file and the kit reach the page, so what a feature may do there is this short list.
export function createDom(doc = document) {
  const win = doc.defaultView;
  const field = /^(input|textarea|select)$/i;      // a select counts: redrawing it closes its open list
  const on = (target, type, fn, opts) => { target.addEventListener(type, fn, opts); return () => target.removeEventListener(type, fn, opts); };
  const link = (href, download) => Object.assign(doc.createElement("a"), { href, download }).click();
  return {
    /** The caret is in a text field inside `node`: a redraw there would eat keystrokes. `only` narrows it to one tag. */
    typingIn(node, only) { const a = doc.activeElement; return !!a && node.contains(a) && (only ? a.tagName === only : field.test(a.tagName)); },
    /** `node` itself has the focus. */
    focusOn: (node) => doc.activeElement === node,
    /** The focus is `node` or something inside it. */
    holdsFocus: (node) => !!doc.activeElement && node.contains(doc.activeElement),
    /** Let go of whatever has the focus, so a field being typed in commits first. */
    blur() { const a = doc.activeElement; if (a && a !== doc.body && typeof a.blur === "function") a.blur(); },
    /** Listen on the page / the window. Each returns the function that stops listening. */
    onPage: (type, fn, opts) => on(doc, type, fn, opts),
    onWindow: (type, fn, opts) => on(win, type, fn, opts),
    /** The browser tab's title, read or set. */
    title: (text) => { if (typeof text === "string") doc.title = text; return doc.title; },
    /** Scroll to the row of a setting (marked data-setting="module.key") and mark it for a few seconds: what a search hit points at. */
    showSetting(name, ms = 3000) {
      const row = [...doc.querySelectorAll("[data-setting]")].find((n) => n.dataset.setting === name);
      if (!row) return false;
      const fold = row.closest("details");
      if (fold) fold.open = true;
      if (typeof row.scrollIntoView === "function") row.scrollIntoView({ block: "center" });
      // The page may draw itself again meanwhile (an answer of the backend): the new row takes the mark over.
      const all = () => [...doc.querySelectorAll("[data-setting]")].filter((n) => n.dataset.setting === name);
      const mark = () => all().forEach((n) => { if (!n.classList.contains("cx-found")) n.classList.add("cx-found"); });
      mark();
      const eye = win.MutationObserver ? new win.MutationObserver(mark) : null;
      if (eye) eye.observe(doc.body, { childList: true, subtree: true });
      setTimeout(() => { if (eye) eye.disconnect(); all().concat(row).forEach((n) => n.classList.remove("cx-found")); }, ms);
      return true;
    },
    /** Whether the keys are named the Mac's way (Cmd) or everybody else's (Ctrl). */
    mac: /Mac|iP(hone|ad)/.test((win.navigator || {}).platform || ""),
    /** A dialog is open, so nothing behind it should react. */
    dialogOpen: () => !!doc.querySelector('[role="dialog"]'),
    /** A dialog that shuts the rest of the page off is open. */
    modalOpen: () => !!doc.querySelector('[aria-modal="true"], [role="alertdialog"]'),
    /** Text is being selected inside `node` (a redraw would cancel the drag). */
    selectingIn(node) { const s = doc.getSelection(); return !!s && !s.isCollapsed && node.contains(s.anchorNode); },
    /** Save a file from a URL the browser may fetch. */
    download: (href, name) => link(href, name),
    /** Save something built in the page (a Blob). */
    saveBlob(blob, name) { const href = URL.createObjectURL(blob); link(href, name); URL.revokeObjectURL(href); },
    /** Open a URL in a new tab. */
    openTab: (url) => win.open(url, "_blank", "noopener"),
    /** Ask for a file with the browser's own chooser -> the File, or null when it was cancelled. */
    pickFile: (accept) => new Promise((resolve) => {
      const input = Object.assign(doc.createElement("input"), { type: "file", accept });
      input.onchange = () => resolve(input.files[0] || null);
      input.oncancel = () => resolve(null);
      input.click();
    }),
    /** How long a media file is, from the browser's own reading of it (null when it cannot say). */
    length: (kind, src) => new Promise((resolve) => {
      const m = doc.createElement(kind === "audio" ? "audio" : "video");
      const done = (v) => { m.removeAttribute("src"); m.load(); resolve(v); };
      m.preload = "metadata";
      m.onloadedmetadata = () => {
        if (Number.isFinite(m.duration)) return done(m.duration);
        m.ondurationchange = m.onseeked = () => { if (Number.isFinite(m.duration)) done(m.duration); };       // a file that does not say (what a browser records): it is known once its end was read
        m.currentTime = 1e7;
      };
      m.onerror = () => done(null);
      setTimeout(() => done(null), 8000);
      m.src = src;
    }),
    /** The width and height of a picture or video, from the browser's own reading of it (null when it cannot say). */
    shape: (src, picture) => new Promise((resolve) => {
      const m = doc.createElement(picture ? "img" : "video");
      const done = (v) => { m.removeAttribute("src"); if (m.load) m.load(); resolve(v); };
      m.onload = m.onloadedmetadata = () => { const w = m.naturalWidth || m.videoWidth, h = m.naturalHeight || m.videoHeight; done(w && h ? [w, h] : null); };
      m.onerror = () => done(null);
      setTimeout(() => done(null), 8000);
      m.preload = "metadata";
      m.src = src;
    }),
    /** A part of the screen by name: "menubar", "main", "zone:0" (Assets, Preview, Properties, Timeline) or "button:<label start>" ("button:=<label>" matches the whole label). */
    landmark(name) {
      if (name === "menubar") return doc.querySelector(".cx-frame-head");
      if (name === "main") return doc.querySelector(".cx-frame-main");
      const [kind, rest] = name.split(/:(.*)/s);
      if (kind === "zone") return doc.querySelectorAll("section.cx-zone")[Number(rest)] || null;
      if (kind === "button") return [...doc.querySelectorAll("button")].sort((a, b) => b.classList.contains("cx-btn") - a.classList.contains("cx-btn")).find((b) => rest.split("|").filter(Boolean).some((r) => (r.startsWith("=") ? b.textContent.trim() === r.slice(1) : b.textContent.trim().startsWith(r)))) || null;       // "a|b": either label (a button that is renamed while it works). A row of a list, such as a project of that name, comes last
      return null;
    },
    /** The page's body, as an anchor for things that float. */
    body: doc.body,
  };
}
