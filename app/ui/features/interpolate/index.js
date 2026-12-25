// Interpolate a finished render with NVIDIA RTX Frame Generation: more frames, same length and sound; the result replaces the render. Never / button beside the rating / always.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { derived, free, freshRenders, keyOf, onGaveUp, pickUpJobs, plays, swap, pickedRenders, take, wentThrough } from "../../shell/renders.js";
import { DEFAULTS, RTX, follow, interpolate, modeLabel } from "./job.js";

/** Whether the backend said that it has no NVIDIA card (and not only that the add-on is off). */
const noCardIn = (r) => Boolean(r && !r.rtx && /no NVIDIA card/.test(r.why || ""));

export default {
  id: "interpolate",
  mount: "timeline.actions",
  needs: ["project", "api", "selection"],
  modules: ["interpolate"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host), busy = new Set(), failures = new Map();
    let asking = false;                                  // several clips at once ask what is missing only once
    const opts = () => ({ ...DEFAULTS, ...(p.pref("interpolateOpts", {}) || {}) });
    // Pressed with nothing to interpolate with: say what would fix it, and take the person there.
    async function suggest() {
      if (asking) return;
      asking = true;
      try { await ask(); } finally { asking = false; }
    }
    async function ask() {
      let all; try { all = await app.api.addons(); } catch { return void c.toast.warn({ text: `The backend does not answer, so whether ${RTX} runs there is not known. Try again once it is connected.` }); }
      const fg = all.find((a) => a.id === "nvidia_rtx");
      if (!fg) return void c.toast.warn({ text: `${RTX} needs an NVIDIA RTX card on Windows or Linux, so it is not available here.` });
      const can = fg.state === "installed" ? await app.api.frameGeneration().catch(() => null) : null;
      const broken = can && !can.rtx && can.why;        // switched on, and it does not work: its own reason, not "install it"
      const pick = await c.modal.choice({ title: "Nothing to interpolate with yet", items: [broken ? { id: "modules", label: `${RTX} does not work here`, hint: can.why } : fg.state === "pending"
        ? { id: "modules", label: `${RTX} is switched on`, hint: "Being installed now. FunUI asks before restarting when it is finished." }
        : { id: "modules", label: `Install ${RTX}`, hint: "Switch it on in Settings ▸ Models & Pipeline, under Other. It needs nvidia-vfx 0.2 or newer and moves an older one up." }] }).result;
      if (pick) app.openSettings(pick);
    }

    let told = false;
    // `job`: an interpolation that was started before this page was loaded; it is only waited for.
    async function run(media, pressed = false, project = null, job = "") {
      if (!media || wentThrough(media, "interpolate")) return;                // never interpolate twice
      const key = keyOf(media), pid = project || p.project.id;
      if (busy.has(key)) return;
      if (!take(media)) return void (pressed && c.toast.info({ text: "This video is being upscaled now. Interpolate it when that is done." }));          // "always": the result comes back as a new render
      busy.add(key); draw();
      if (failures.has(key)) { failures.get(key).remove(); failures.delete(key); }
      try {
        // Only counts when this machine has it on right now: a project saved elsewhere may still say "always"
        const can = job ? { rtx: true } : await app.api.frameGeneration().catch(() => null);
        if (!pressed && can && !can.rtx && noCardIn(can)) return;               // Settings shows it greyed and says why; there is nothing to do about it
        if (!can || !can.rtx)
          return void (pressed ? suggest() : (can && told) || (told = Boolean(can), c.toast.warn({ text: `Interpolate "always" is skipped: ${(can && can.why) || "the backend does not answer"}` })));       // once, not at every render
        if (!job) c.toast.info({ text: `Interpolating with ${RTX}…` });
        const out = await (job ? follow(app.api, job) : interpolate(app.api, media, opts(), undefined, pid));
        derived(media, out, "interpolate");
        let shown = false;
        const swapped = await p.addMadeTo(pid, (pr, copy) => { const n = swap(pr, media, out); if (!copy) shown = plays(pr, out); return n > 0; });
        if (!swapped) c.toast.warn({ text: "Interpolated, but the clip it was for is not in the project any more. Its file is under Generated in Settings ▸ Generated & Output Files until FunUI starts again." });
        else c.toast.good({ text: shown ? `Interpolated: the render now plays at ${opts().multiplier} times the frames.` : `Interpolated: the version with ${opts().multiplier} times the frames is in Takes. The clip plays another take now.` });
      } catch (err) {
        if (err.stopped) c.toast.info({ text: "Interpolate stopped. The render stays as it was." });
        else failures.set(key, c.notice.post({ id: `interpolate-failed-${key}`, tone: "danger", title: "Interpolate failed", text: err.message }));       // it may end long after it was started, so it stays until it is closed
      }
      finally { free(media); busy.delete(key); draw(); }
    }

    function draw() {
      const media = p.pref("interpolateMode", "never") === "button" ? pickedRenders(p.project, sel) : [];
      if (!media.length) return put();
      const todo = media.filter((m) => !wentThrough(m, "interpolate")), working = todo.some((m) => busy.has(keyOf(m)));
      put(c.button.sm({ label: todo.length ? "Interpolate" : "Interpolated", minChars: 13, tone: "ghost", busy: working, disabled: todo.every((m) => busy.has(keyOf(m))),
        title: media.length > 1 ? `Add in-between frames to the ${media.length} picked videos with NVIDIA RTX. The originals stay in the takes.` : "Add in-between frames to this video with NVIDIA RTX. The original stays in the takes.",
        onClick: () => pickedRenders(p.project, sel).filter((m) => !wentThrough(m, "interpolate")).forEach((m) => run(m, true)) }).node);
    }

    // Upscale goes first when both are on "always"; when it cannot (no model, no RTX, an error) the render is interpolated as it is
    onGaveUp((media, step) => { if (step === "upscale" && p.pref("interpolateMode", "never") === "always") run(media); });

    const fresh = freshRenders();                        // "Always": every new render is interpolated
    const watch = () => {
      const made = fresh(p.project);
      if (p.pref("interpolateMode", "never") !== "always") return;
      const pending = (m) => p.pref("upscaleMode", "never") === "always" && !wentThrough(m, "upscale");   // Upscale goes first; its result comes back as a new render
      made.filter((m) => !pending(m)).forEach((media) => run(media));
    };

    app.editorSettings.push(() => {
      const page = c.region.stack({ gap: "md" });
      const set = (k, v) => { p.setPref("interpolateOpts", { ...opts(), [k]: v }); draw(); };
      const paint = (r) => {
        const o = opts(), never = p.pref("interpolateMode", "never") === "never", noCard = noCardIn(r);
        page.set([
          c.label.section({ text: "Interpolate finished renders" }),
          c.hint.default({ text: "Adds in-between frames to a finished video and puts the result on the clip; the original stays in the scene's takes. The length and the sound stay, the frame rate goes up." }),
          c.settingsRow.default({ label: "Interpolate", hint: noCard ? "Needs an NVIDIA RTX card, and this backend has none, so renders stay as they are." : "Never, with a button beside the rating, or on every new render.", control: c.select.md({ label: "Interpolate", disabled: noCard, value: p.pref("interpolateMode", "never"),
            options: [{ value: "never", label: "Never" }, { value: "button", label: "With a button" }, { value: "always", label: "On every render" }], onChange: (v) => { p.setPref("interpolateMode", v); draw(); paint(r); } }) }),
          ...(r && r.rtx ? [
            c.settingsRow.default({ under: true, label: "Frames", hint: "2 times turns 24 fps into 48 fps.", control: c.select.md({ label: "Frames", disabled: never, value: String(o.multiplier), onChange: (v) => set("multiplier", Number(v)),
              options: Array.from({ length: r.rtx.max_multiplier - 1 }, (_, i) => ({ value: String(i + 2), label: `${i + 2} times` })) }) }),
            c.settingsRow.default({ label: "Quality", hint: "Fast is for a quick look, Best for the final video.", control: c.select.md({ label: "Quality", disabled: never, value: o.mode, onChange: (v) => set("mode", v),
              options: r.rtx.modes.map((m) => ({ value: m, label: modeLabel(m) })) }) }),
            c.toggle.default({ label: "10-bit processing", hint: "More precise colour inside the interpolation. The saved video stays 8-bit.", checked: o.tenbit, disabled: never, onChange: (v) => set("tenbit", v) }),
          ] : r === null ? [] : [c.banner.warn({ text: !r.rtx_offered ? `The backend does not answer, so whether ${RTX} runs there is not known. Open this page again once it is connected.` : r.why || `${RTX} is not installed or is switched off: switch it on in Settings ▸ Models & Pipeline and restart the backend.` })]),
        ]);
      };
      paint(null);
      app.api.frameGeneration().then(paint).catch(() => page.set([c.banner.warn({ text: "Could not read the frame generation setup." })]));
      return page;
    });

    const pickUp = pickUpJobs(app.api, p, "interpolate", (j) => run(j.media, false, j.project_id, j.job_id));
    draw(); watch(); pickUp();
    return app.on(() => { watch(); draw(); pickUp(); });
  },
};
