// "✦ Helper": ask the model to act on the project. Its own feature: it announces a button on the Composer's row and a switch in
// Settings > Editor, and is absent when the prompt enhancer module is. Off until the person turns it on, with a warning.
import { composer as c } from "../../composer/composer.js";
import { openHelper, helperState } from "./window.js";

const RISK = "Use at your own risk. The Helper can change almost anything in FunUI: scenes, prompts, variables, shortcuts, settings, model files and the whole pipeline. How exactly a change matches what you asked depends heavily on the model you chose, and nobody can promise that it follows instructions correctly. Read every change before you press Allow. Changes to shortcuts and to the pipeline are not covered by Undo.";

export default {
  id: "helper",
  mount: "timeline.status",
  needs: ["project", "api", "editorSettings"],
  modules: ["conditioning_prompt_enhancer"],
  setup({ host, app }) {
    const button = c.button.sm({ icon: "✦", label: "Helper", tone: "neutral", title: "Ask the model to change the project", onClick: () => openHelper(app, button) });
    // The window may be closed or the page in the background: the button and the tab title say that the Helper works or waits for an answer.
    const title = typeof document !== "undefined" ? document.title : "";
    const state = (s) => {
      const waiting = s.waiting > 0;
      button.setLabel(waiting ? "Helper: answer needed" : s.working > 0 ? "Helper: working…" : "Helper");
      if (button.node.setAttribute) button.node.setAttribute("title", waiting ? "The Helper is waiting for your answer" : "Ask the model to change the project");
      if (typeof document !== "undefined") document.title = waiting ? `● Helper asks - ${title}` : title;
    };
    const offState = helperState.on(state);
    const show = () => { button.node.hidden = app.project.pref("helper", false) !== true; };
    const first = () => { if (host.firstElementChild !== button.node) host.prepend(button.node); };       // the row starts with the Helper, whichever feature added its button later
    const keepFirst = typeof MutationObserver === "function" ? new MutationObserver(first) : null;
    const section = () => c.region.stack({ gap: "sm", children: [
      c.toggle.default({ label: "Helper", hint: "A button that opens a chat where the model can change your project, prompts, shortcuts and settings when you ask. You allow each change first.",
        checked: app.project.pref("helper", false) === true, onChange: async (v) => {
          if (v && !(await c.modal.dialogue({ title: "Switch on the Helper?", message: RISK, tone: "danger", confirmLabel: "I understand, switch it on" }).result)) { app.project.setPref("helper", false); show(); return; }
          app.project.setPref("helper", v); show();
        } }),
      c.toggle.default({ label: "Helper comments in the chat", hint: "Show what the Helper writes between its actions as grey lines in the chat, not only inside its thinking line.",
        checked: app.project.pref("helper_comments", false) === true, onChange: (v) => { app.project.setPref("helper_comments", v); } }),
      c.banner.warn({ text: RISK })] });
    show();
    first();
    if (keepFirst) keepFirst.observe(host, { childList: true });
    const off = app.on(show);
    app.editorSettings.push(section);                   // last, so a setup that failed above leaves nothing behind
    return () => { off(); offState(); if (keepFirst) keepFirst.disconnect(); app.editorSettings.splice(app.editorSettings.indexOf(section) >>> 0, 1); button.destroy(); };
  },
};
