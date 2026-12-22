// Project Setup Wizard: look, a name and a model's starting point, then the tour offer. Opens from File ▸ Project Setup Wizard.
import { composer as c } from "../../composer/composer.js";

export default {
  id: "wizard",
  mount: "menubar.menus",
  needs: ["project", "api", "pipeline", "theme"],
  setup({ app }) {
    let win = null;
    const ctx = { name: "Untitled montage", tour: true };
    let step = 0;

    const STEPS = [
      { title: "Choose your look", sub: "You can change this any time in Settings ▸ Appearance.", body: () => c.segmented.md({ label: "Colour scheme", value: app.theme.get(), onChange: (v) => app.theme.apply(v),
        options: [{ value: "dark", label: "Dark" }, { value: "light", label: "Light" }, { value: "auto", label: "Auto" }] }) },
      { title: "Name it", sub: "You can rename it later in the project settings.", body: () => c.region.stack({ gap: "sm", children: [
        c.field.default({ label: "Project name", control: c.input.md({ label: "Project name", value: ctx.name, onInput: (v) => { ctx.name = v; } }) }) ] }) },
      { title: "Want the guided tour?", sub: "A walk through the screen, one part at a time. It changes nothing; Help ▸ Start tour runs it again.", body: () => c.toggle.default({ label: "Show me around when I finish", checked: ctx.tour, onChange: (v) => { ctx.tour = v; } }) },
    ];

    let busy = false;
    async function finish() {
      if (busy) return;
      busy = true;
      try {
        await app.project.newProject((ctx.name || "").trim() || "Untitled montage");
      } catch (err) { busy = false; return c.toast.warn({ text: `Could not make the project: ${err.message}` }); }
      busy = false;
      close();
      if (ctx.tour) setTimeout(() => app.say("tour.start"), 300);
    }
    const close = () => { if (win) { const w = win; win = null; w.close("done"); } };
    function draw() {
      const s = STEPS[step], last = step === STEPS.length - 1;
      body(s);
      win.setFooter({ start: step ? [c.button.sm({ label: "Back", tone: "ghost", onClick: () => { step -= 1; draw(); } })] : [],
        actions: [c.button.sm({ label: last ? "Create project" : "Continue", tone: "primary", onClick: () => (last ? finish() : (step += 1, draw())) })] });
    }
    const slot = c.region.stack({ gap: "md" });
    const body = (s) => (slot.set([c.label.section({ text: `${step + 1} / ${STEPS.length} · ${s.title}` }), c.hint.default({ text: s.sub }), s.body()]), slot);
    async function open() {
      if (win) return;
      step = 0; ctx.name = "Untitled montage"; ctx.tour = true;
      win = c.modal.generic({ title: "Project Setup", size: "md", steady: "short", closeOnOutside: false, body: body(STEPS[0]), onClose: () => { win = null; } });
      draw();
    }
    app.has.add("wizard");
    const off = app.on((what) => { if (what === "wizard.open") open(); });
    return () => { off(); app.has.delete("wizard"); };
  },
};
