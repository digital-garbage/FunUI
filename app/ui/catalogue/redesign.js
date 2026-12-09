// Prototype for the v6 redesign: the inset settings pattern, the Sampler card and a compact Scene panel,
// built from kit elements and made-up values only. Not wired to anything.
import { composer as c } from "../composer/composer.js";

const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };

const select = (options, value) => c.select.md({ options: options.map((o) => ({ value: o, label: o })), value });

// Sampler: essentials pinned, every sampling feature folded behind one line that says whether it is on.
function samplerCard() {
  const pinned = c.inset.group({
    rows: [
      c.settingsRow.default({ label: "Steps", control: c.stepper.md({ value: 8, min: 1, max: 60 }) }),
      c.settingsRow.default({ label: "Sampler", control: select(["euler", "res_2s", "dpmpp_2m"], "euler") }),
      c.settingsRow.default({ label: "Scheduler", control: select(["linear_quadratic", "bong_tangent", "simple"], "bong_tangent") }),
      c.settingsRow.default({ label: "Seed", hint: "New every Generate", control: c.toggle.default({ checked: true }) }),
    ],
  });
  const fold = (label, summary, on, rows, open = false) => c.inset.fold({ label, summary, on, open, rows });
  const stack = c.region.stack({ gap: "sm", children: [
    fold("Few-step", "on · pi_h3 · 4 steps", true, [
      c.settingsRow.default({ label: "Mode", control: select(["pi_h3", "ptd", "anyflow"], "pi_h3") }),
      c.settingsRow.default({ label: "Steps", hint: "Replaces Steps above.", control: c.stepper.md({ value: 4, min: 1, max: 12 }) }),
    ], true),
    fold("Turbo sampler", "on · shift 3", true, [
      c.settingsRow.default({ label: "Shift", hint: "Structure versus detail.", control: c.number.md({ value: 3, min: 1, max: 10, step: 0.5, precision: 1 }) }),
      c.settingsRow.default({ label: "Stage-aware steps", control: c.toggle.default({ checked: true }) }),
    ]),
    fold("Attention explorer", "off", false, [c.settingsRow.default({ label: "Enabled", control: c.toggle.default({ checked: false }) })]),
    fold("Noise merge", "off", false, [c.settingsRow.default({ label: "Enabled", control: c.toggle.default({ checked: false }) })]),
    fold("Two stages", "on · finish at full size", true, [c.settingsRow.default({ label: "Finish at full size by", control: select(["Steppe H3", "Lanczos"], "Steppe H3") })]),
  ] });
  return c.panel.default({ title: "Sampler", body: c.region.stack({ gap: "lg", children: [pinned, c.label.section({ text: "Features" }), stack] }) });
}

// Scene settings: essentials open, the rest folded.
function scenePanel() {
  const prompt = c.inset.group({ label: "Prompt", rows: [c.settingsRow.default({ label: "A fox runs through snow", control: c.button.sm({ label: "Edit" }) })] });
  const fold = (label, summary, rows, open) => c.inset.fold({ label, summary, rows, open });
  return c.panel.default({ title: "Scene 1", body: c.region.stack({ gap: "md", children: [
    prompt,
    fold("Length", "97 frames · 24 fps", [
      c.settingsRow.default({ label: "Frames", control: c.stepper.md({ value: 97, min: 1 }) }),
      c.settingsRow.default({ label: "FPS", control: select(["Project", "24", "30"], "Project") }),
    ], true),
    fold("Pictures", "1 picture · 0 references", [c.settingsRow.default({ label: "Picture", control: c.button.sm({ label: "Browse" }) })]),
    fold("Prefix", "inherits project", [c.settingsRow.default({ label: "Own prefix", hint: "Text before this scene's prompt.", control: c.toggle.default({ checked: false }) })]),
    fold("Audio", "none", [c.settingsRow.default({ label: "Track", control: c.button.sm({ label: "Add" }) })]),
  ] }) });
}

const page = document.getElementById("catalogue");
const widths = [["Docked column, 300px", "300px"], ["Window, 460px", "460px"]];
for (const [name, make] of [["Sampler card", samplerCard], ["Scene panel", scenePanel]]) {
  const sec = el("section", "cat-section");
  sec.append(el("h2", null, name));
  const row = el("div", "cat-specimens");
  for (const [cap, w] of widths) {
    const cell = el("div", "cat-specimen");
    cell.style.inlineSize = w; cell.dataset.cap = cap;
    const node = make().node; node.style.inlineSize = "100%"; cell.append(node);
    row.append(cell);
  }
  sec.append(row);
  page.append(sec);
}
