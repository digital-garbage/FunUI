// "Helper": ask the model to act on the project. Its own feature: it announces a button on the Composer's row and a switch in
// Settings > Editor, and is absent when the prompt enhancer module is. Off until the person turns it on, with a warning.
import { composer as c } from "../../composer/composer.js";
import { openHelper, helperState } from "./window.js";

const RISK = "Use at your own risk. The Helper can change almost anything in FunUI: scenes, prompts, variables, shortcuts, settings, model files and the whole pipeline. How exactly a change matches what you asked depends heavily on the model you chose, and nobody can promise that it follows instructions correctly. Read every change before you press Allow. Each change it makes has an Undo button in the Helper window until the page is reloaded.";

export default {
  id: "helper",
  mount: "timeline.status",
  needs: ["project", "api", "editorSettings", "dom"],
  modules: ["conditioning_prompt_enhancer"],
  setup({ host, app }) {
    const button = c.button.sm({ icon: "sparkles", label: "Helper", tone: "neutral", title: "Ask the model to change the project", onClick: () => openHelper(app, button) });
    // The window may be closed or the page in the background: the button and the tab title say that the Helper works or waits for an answer.
    const title = app.dom.title();
    // After a reload the request goes on on the server, and only the window follows it: until that is opened, the server is asked how it stands.
    let far = { running: false, questions: 0 }, timer = 0, gone = false;
    const ask = async () => {
      clearTimeout(timer);
      const open = app.project.project, id = open && open.id;
      far = { running: false, questions: 0 };
      if (id && helperState.working === 0 && app.project.pref("helper", false) === true && app.api.enhancerChatState) far = await app.api.enhancerChatState(`helper:${id}`).catch(() => far) || far;
      if (gone || (app.project.project || {}).id !== id) return;
      state(helperState);
      if (far.running && helperState.working === 0) timer = setTimeout(ask, 3000);
    };
    const state = (s) => {
      const waiting = s.waiting > 0 || (s.working === 0 && far.questions > 0);
      button.setLabel(waiting ? "Helper: answer needed" : s.working > 0 || far.running ? "Helper: working…" : "Helper");
      if (button.node.setAttribute) button.node.setAttribute("title", waiting ? "The Helper is waiting for your answer" : "Ask the model to change the project");
      app.dom.title(waiting ? `● Helper asks - ${title}` : title);
    };
    const offState = helperState.on((s) => { if (s.working > 0) far = { running: false, questions: 0 }; state(s); });
    const show = () => { button.node.hidden = app.project.pref("helper", false) !== true; };
    button.node.dataset.row = "helper";       // the Composer button keeps this one beside Sampler, after the status and the current task
    const section = () => { const page = c.region.stack({ gap: "sm" }); const draw = () => page.set([
      c.label.section({ text: "Assistant" }),
      c.toggle.default({ label: "Helper", hint: "A button that opens a chat where the model can change your project, prompts, shortcuts and settings when you ask. You allow each change first.",
        checked: app.project.pref("helper", false) === true, onChange: async (v) => {
          if (v && !(await c.modal.dialogue({ title: "Switch on the Helper?", message: RISK, tone: "danger", confirmLabel: "I understand, switch it on" }).result)) { app.project.setPref("helper", false); show(); draw(); return; }
          app.project.setPref("helper", v); show(); draw();
        } }),
      c.toggle.default({ under: true, disabled: app.project.pref("helper", false) !== true, label: "Helper comments in the chat", hint: "Show what the Helper writes between its actions as grey lines in the chat, not only inside its thinking line.",
        checked: app.project.pref("helper_comments", false) === true, onChange: (v) => { app.project.setPref("helper_comments", v); } }),
      c.banner.warn({ text: RISK })]); draw(); return page; };
    show();
    host.append(button.node);
    const off = app.on((what) => { show(); if (what === "open" || what === "backend") ask(); });
    ask();
    app.editorSettings.push(section);                   // last, so a setup that failed above leaves nothing behind
    return () => { gone = true; clearTimeout(timer); off(); offState(); app.editorSettings.splice(app.editorSettings.indexOf(section) >>> 0, 1); button.destroy(); };
  },
};
