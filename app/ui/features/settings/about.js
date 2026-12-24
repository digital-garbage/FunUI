// About FunUI: which build this is, and the machine the backend runs on (which on a rental is not this browser's).
import { composer as c } from "../../composer/composer.js";

const facts = (rows, label, footnote) => { const made = rows.filter(([, v]) => v).map(([k, v]) => c.settingsRow.default({ label: k, control: c.text.sm({ text: String(v) }) })); return made.length ? [c.inset.group({ label, rows: made, footnote })] : []; };


/** The graphics devices of the machine, one row each: [label, "name · VRAM · compute capability"]. With one card the label is "Graphics",
 *  with several it is the device's own name (cuda:0, cuda:1), which is what a job is sent to. */
export function graphicsRows(sys) {
  const gpus = (sys && sys.gpus) || [];
  if (!gpus.length) return [["Graphics", sys && sys.mps ? "Apple GPU (MPS)" : "CPU only"]];
  return gpus.map((g, i) => [gpus.length > 1 ? (g.device || `cuda:${i}`) : "Graphics",
    [g.name, g.vram_gb && `${g.vram_gb} GB`, g.capability].filter(Boolean).join(" · ") || "unknown card"]);
}

// What the backend says about its machine does not change while it runs, so it is asked once. The page reloads when the backend
// restarts or another one is chosen (maintenance.js), which empties this.
let known = null;
export const forgetSystem = () => { known = null; };
export const machine = (api) => (known || (known = api.system().catch((err) => { known = null; return null; })));

export const about = (api) => function mount() {
  const body = c.region.stack({ gap: "sm", label: "About" });
  body.set([c.hint.busy({ text: "Looking…" })]);
  Promise.all([api.gitStatus().catch(() => ({})), machine(api)]).then(([git, sys]) => {
    const major = String(git.version || "").split(".")[0];
    const mem = (sys && sys.memory) || {}, cpu = (sys && sys.cpu) || {}, disk = (sys && sys.disk) || {}, torch = (sys && sys.torch) || {};
    body.set([
      c.hero.default({ title: `FunUI${major ? ` ${major}` : ""}`, hint: [git.codename && `“${git.codename}”`, "Cutting Room"].filter(Boolean).join(" · ") }),
      ...facts([["Version", git.version], ["Commit", git.commit && String(git.commit).slice(0, 7)], ["Branch", git.branch]]),
      ...(sys ? [...facts([["Chip", cpu.name], ["Memory", mem.total_gb != null && `${mem.total_gb} GB`],
          ...graphicsRows(sys),
          ["Storage", disk.total_gb != null && `${disk.total_gb} GB`]], "Hardware"),
        ...facts([["System", sys.os], ["Python", sys.python], ["Torch", [torch.version, torch.cuda && `CUDA ${torch.cuda}`].filter(Boolean).join(" · ")], ["Host", sys.host]], "Software", "The machine the backend runs on, not this browser.")] : [c.hint.default({ text: "Machine details are not available from this server." })]),
    ]);
  });
  return body;
};

/** "Is this machine ready to generate?": the rows core/readiness.py reports, worst first. */
export const readiness = (api) => function mount() {
  const body = c.region.stack({ gap: "sm", label: "Ready to generate" });
  const MARK = { ok: "✓", warn: "!", fail: "✗" }, TONE = { ok: "good", warn: "warn", fail: "danger" }, ORDER = { fail: 0, warn: 1, ok: 2 };
  const run = async () => {
    body.set([c.hint.busy({ text: "Checking…" })]);
    let rows;
    try { rows = (await api.readiness()).rows; } catch (err) { return body.set([c.banner.warn({ text: `Could not check: ${err.message}` }), check, timing]); }
    const bad = rows.filter((r) => r.level !== "ok").length;
    body.set([check, timing, bad ? c.banner.warn({ text: `${bad} thing${bad > 1 ? "s" : ""} to look at.` }) : c.banner.good({ text: "Nothing in the way." }),
      c.inset.group({ rows: [...rows].sort((a, b) => ORDER[a.level] - ORDER[b.level]).map((r) => c.settingsRow.default({ label: r.text, control: c.chip[TONE[r.level]]({ label: MARK[r.level] }) })) })]);
  };
  const check = c.button.sm({ label: "Check this machine", tone: "ghost", title: "Look for what a first generation on this machine could trip over", onClick: run });
  // Times the card on the three things a sampling step is made of, so two torch builds (or two cards) can be compared without a full run.
  const time = async () => {
    body.set([c.hint.busy({ text: "Timing the card (a few seconds)…" })]);
    let rows;
    try { rows = (await api.kernelSpeed()).rows; } catch (err) { return body.set([c.banner.warn({ text: `Could not time it: ${err.message}` }), check, timing]); }
    body.set([check, timing, ...rows.map((r) => c.settingsRow.default({ label: r.text, control: c.chip[TONE[r.level]]({ label: MARK[r.level] }) }))]);
  };
  const timing = c.button.sm({ label: "Time the card", tone: "ghost", title: "Measures for a few seconds how fast the graphics card computes. Compare the numbers with another card, or before and after switching torch.", onClick: time });
  machine(api).then((sys) => { if (sys && !(sys.gpus || []).length) { timing.setDisabled(true); timing.node.title = "This backend has no NVIDIA card to time."; } });
  body.set([c.hint.default({ text: "Checks ffmpeg and the video encoders, the GPU and its free memory, the Python packages and add-ons the backend needs, and whether they load with the installed torch." }), check, timing]);
  return body;
};
