// Upscale a finished render with a model from the backend's upscale_models folder, or with NVIDIA RTX Super Resolution; the result replaces the render. Never / button beside the rating / always.
import { composer as c } from "../../composer/composer.js";
import { inPlace } from "../../shell/place.js";
import { derived, free, freshRenders, gaveUp, pickUpJobs, pickedRenders, take, wentThrough } from "../../shell/renders.js";
import { RTX, RTX_DEFAULTS, keepsSize, keyOf, follow, plays, qualityLabel, swap, upscale } from "./job.js";

export default {
  id: "upscale",
  mount: "timeline.actions",
  needs: ["project", "api", "selection"],
  modules: ["render"],
  setup({ host, app }) {
    const p = app.project, sel = app.selection;
    const put = inPlace(host), busy = new Set(), failures = new Map(), heavy = new Set();
    let asking = false;                                  // several clips at once ask what is missing only once

    const rtxOn = () => p.pref("upscaleEngine", "model") === "rtx";
    const rtxOpts = () => ({ ...RTX_DEFAULTS, ...(p.pref("upscaleRtx", {}) || {}) });
    // Pressed with nothing to upscale with: say what would fix it, and take the person there.
    async function suggest() {
      if (asking) return;
      asking = true;
      try { await ask(); } finally { asking = false; }
    }
    async function ask() {
      let all = []; try { all = await app.api.addons(); } catch { /* no add-on list: the model way alone */ }
      const vsr = all.find((a) => a.id === "nvidia_rtx");
      const offer = await app.api.upscaleModels().catch(() => null);
      const broken = vsr && vsr.state === "installed" && offer && !offer.rtx && offer.why, files = ((offer && offer.models) || []).length;
      const items = [
        ...(vsr ? [broken ? { id: "modules", label: "NVIDIA RTX does not work here", hint: offer.why }
          : vsr.state === "installed" ? { id: "editor", label: "Use NVIDIA RTX upscaling", hint: "It is installed: pick it as the Engine in Settings ▸ Editor." }
          : vsr.state === "pending" ? { id: "modules", label: "NVIDIA RTX is switched on", hint: "Being installed now. FunUI asks before restarting when it is finished." }
          : { id: "modules", label: "Install NVIDIA RTX", hint: "AI upscaling and frame interpolation, no model file needed. Switch it on in Settings ▸ Models & Pipeline, under Other." }] : []),
        { id: "editor", label: "Pick an upscale model file", hint: files ? `The backend has ${files === 1 ? "one" : files}: pick one in Settings ▸ Editor.` : "Put an upscale model (.safetensors) in the backend's models/upscale_models folder, then pick it in Settings ▸ Editor." }];
      const pick = await c.modal.choice({ title: files ? "No upscaler is picked yet" : "Nothing to upscale with yet", items }).result;
      if (pick) app.openSettings(pick);
    }

    /** Start an upscale with the engine that is set, and wait for it. -> the larger video, or null when there is nothing to upscale with (said here). */
    async function begin(media, pressed, pid, giveUp) {
      // RTX only counts when this machine has it on right now: a project saved elsewhere may still say "rtx"
      const offer = rtxOn() ? await app.api.upscaleModels().catch(() => null) : null;
      if (rtxOn() && !(offer && offer.rtx)) {
        giveUp();
        c.toast.warn({ text: offer && offer.why ? `Not upscaled with ${RTX}: ${offer.why} Or pick Upscale model as the Engine in Settings ▸ Editor.` : "Not upscaled: the backend does not answer." });
        return null;
      }
      const model = rtxOn() ? RTX : p.pref("upscaleModel", "");
      if (!model) {
        if (pressed) suggest(); else { giveUp(); c.toast.warn({ text: "Upscale: pick a model or NVIDIA RTX Super Resolution in Settings ▸ Editor." }); }
        return null;
      }
      c.toast.info({ text: `Upscaling with ${model}…` });
      if (model !== RTX) { heavy.add(keyOf(media)); app.has.add("upscale.model"); }          // Generate waits: an upscale model shares the backend's model memory
      return upscale(app.api, media, model, undefined, rtxOn() ? rtxOpts() : undefined, pid);
    }

    // `job`: an upscale that was started before this page was loaded; it is only waited for.
    async function run(media, pressed = false, project = null, job = "") {
      if (!p.project) return;
      if (!media || wentThrough(media, "upscale")) return;                    // never upscale twice, even after an interpolation in between
      const key = keyOf(media), pid = project || p.project.id;
      if (busy.has(key)) return;
      if (!take(media)) return void (pressed && c.toast.info({ text: "This video is being interpolated now. Upscale it when that is done." }));          // "always": the result comes back as a new render
      let mine = true;
      const release = () => { if (mine) { mine = false; free(media); } };
      const giveUp = () => { release(); gaveUp(media, "upscale"); };           // Interpolate may take the video over right there
      busy.add(key); draw();
      if (failures.has(key)) { failures.get(key).remove(); failures.delete(key); }
      try {
        const out = await (job ? follow(app.api, job) : begin(media, pressed, pid, giveUp));
        if (!out) return;
        derived(media, out, "upscale");
        let shown = false;
        const swapped = await p.addMadeTo(pid, (pr, copy) => { const n = swap(pr, media, out); if (!copy) shown = plays(pr, out); return n > 0; });
        if (!swapped) c.toast.warn({ text: "Upscaled, but the clip it was for is not in the project any more. Its file is under Generated in Settings ▸ Generated & Output Files until FunUI starts again." });
        else c.toast.good({ text: shown ? "Upscaled: the render now plays the larger video." : "Upscaled: the larger video is in Takes. The clip plays another take now." });
      } catch (err) {
        if (err.stopped) c.toast.info({ text: "Upscale stopped. The render stays as it was." });
        else {       // it may end long after it was started, so it stays until it is closed
          giveUp();
          failures.set(key, c.notice.post({ id: `upscale-failed-${key}`, tone: "danger", title: "Upscale failed", text: err.message }));
        }
      }
      finally { release(); busy.delete(key); heavy.delete(key); if (!heavy.size) app.has.delete("upscale.model"); draw(); }
    }

    function draw() {
      const media = p.pref("upscaleMode", "never") === "button" ? pickedRenders(p.project, sel) : [];
      if (!media.length) return put();
      const todo = media.filter((m) => !wentThrough(m, "upscale")), working = todo.some((m) => busy.has(keyOf(m)));
      put(c.button.sm({ label: todo.length ? "Upscale" : "Upscaled", minChars: 10, tone: "ghost", busy: working, disabled: todo.every((m) => busy.has(keyOf(m))),
        title: media.length > 1 ? `Upscale the ${media.length} picked videos with the engine picked in Settings ▸ Editor. The originals stay in the takes.` : "Upscale this video with the engine picked in Settings ▸ Editor. The original stays in the takes.",
        onClick: () => pickedRenders(p.project, sel).filter((m) => !wentThrough(m, "upscale")).forEach((m) => run(m, true)) }).node);
    }

    const fresh = freshRenders();                        // "Always": every new render is upscaled
    const watch = () => { const made = fresh(p.project); if (p.pref("upscaleMode", "never") === "always") made.forEach((media) => run(media)); };

    app.editorSettings.push(() => {
      const page = c.region.stack({ gap: "md" });
      const set = (k, v) => { p.setPref("upscaleRtx", { ...rtxOpts(), [k]: v }); draw(); if (k === "quality" || k === "resize") paint(info); };       // only these change which rows there are; a redraw takes the cursor out of the next field
      const gone = (v) => ({ value: v, label: `${v} (missing)` });
      const never = () => p.pref("upscaleMode", "never") === "never";
      const rtxRows = (r) => {
        const o = rtxOpts(), disabled = never(), same = keepsSize(o.quality);
        return [
          c.settingsRow.default({ under: true, label: "Quality", hint: "Upscale is for normal videos, High bitrate for clean ones. Denoise and Deblur fix a video at its own size.", control: c.select.md({ label: "Quality", disabled, value: o.quality, onChange: (v) => set("quality", v),
            options: (r.rtx.qualities || []).map((q) => ({ value: q, label: qualityLabel(q) })) }) }),
          ...(same ? [c.hint.default({ text: "This quality keeps the video's size, so there is no scale." })] : [
            c.settingsRow.default({ label: "Size by", hint: "A multiplier of the video's size, or one fixed size.", control: c.select.md({ label: "Size by", disabled, value: o.resize, onChange: (v) => set("resize", v),
              options: [{ value: "scale", label: "Scale by multiplier" }, { value: "size", label: "Target dimensions" }] }) }),
            ...(o.resize === "scale"
              ? [c.settingsRow.default({ under: true, label: "Scale", hint: "1 to 4 times.", control: c.slider.readout({ label: "Scale", disabled, value: o.scale, min: 1, max: 4, step: 0.05, precision: 2, onCommit: (v) => set("scale", v) }) })]
              : [c.settingsRow.default({ under: true, label: "Width", hint: "In pixels, 64 to 8192. Rounded to a multiple of 8.", control: c.number.md({ label: "Width", disabled, value: o.width, min: 64, max: 8192, step: 8, precision: 0, onChange: (v) => set("width", v) }) }),
                 c.settingsRow.default({ under: true, label: "Height", hint: "In pixels, 64 to 8192. Rounded to a multiple of 8.", control: c.number.md({ label: "Height", disabled, value: o.height, min: 64, max: 8192, step: 8, precision: 0, onChange: (v) => set("height", v) }) })])]),
          c.settingsRow.default({ label: "Strength", hint: "How much of the effect to apply.", control: c.slider.readout({ label: "Strength", disabled, value: o.strength, min: 0, max: 1, step: 0.05, precision: 2, onCommit: (v) => set("strength", v) }) }),
          c.toggle.default({ label: "10-bit processing", hint: "More precise colour inside the upscale. The saved video stays 8-bit.", checked: o.tenbit, disabled, onChange: (v) => set("tenbit", v) }),
        ];
      };
      let info = null;
      const paint = (r) => {
        info = r;
        const chosen = p.pref("upscaleEngine", "model"), models = r === null ? null : r.models || [];
        page.set([
          c.label.section({ text: "Upscale finished renders" }),
          c.hint.default({ text: "Runs an upscale over a finished video and puts the result on the clip. The original stays in the scene's takes." }),
          c.settingsRow.default({ label: "Upscale", hint: "Never, with a button beside the rating, or on every new render.", control: c.select.md({ label: "Upscale", value: p.pref("upscaleMode", "never"),
            options: [{ value: "never", label: "Never" }, { value: "button", label: "With a button" }, { value: "always", label: "On every render" }], onChange: (v) => { p.setPref("upscaleMode", v); paint(info); } }) }),
          c.settingsRow.default({ under: true, label: "Engine", hint: r && r.rtx ? "An upscale model from a file, or the RTX card's own upscaler." : r && r.why ? `An upscale model from a file. ${r.why}` : "An upscale model from a file.",
            control: c.select.md({ label: "Engine", disabled: never(), value: chosen, onChange: (v) => { p.setPref("upscaleEngine", v); paint(info); },
              options: [{ value: "model", label: "Upscale model" }, ...(r && r.rtx ? [{ value: "rtx", label: RTX }] : chosen === "rtx" ? [{ value: "rtx", label: `${RTX} (not installed)` }] : [])] }) }),
          ...(chosen === "rtx" ? (r && r.rtx ? rtxRows(r) : r === null ? [c.hint.busy({ text: "Loading…" })] : [c.banner.warn({ text: r && !r.rtx_offered ? `The backend does not answer, so whether ${RTX} runs there is not known. Open this page again once it is connected.` : (r && r.why) || `${RTX} is not installed or is switched off: switch it on in Settings ▸ Models & Pipeline and restart the backend.` })])
            : [c.settingsRow.default({ under: true, label: "Model", hint: "From the backend's models/upscale_models folder.", control: models === null ? c.hint.busy({ text: "Loading…" })
              : c.select.md({ label: "Model", disabled: never(), value: p.pref("upscaleModel", ""), onChange: (v) => p.setPref("upscaleModel", v),
                options: [{ value: "", label: models.length ? " -  pick a model  - " : "No model files" }, ...models.map((m) => ({ value: m, label: m })),
                  ...(p.pref("upscaleModel", "") && !models.includes(p.pref("upscaleModel", "")) ? [gone(p.pref("upscaleModel", ""))] : [])] }) })]),
        ]);
      };
      paint(null);
      app.api.upscaleModels().then(paint).catch(() => page.set([c.banner.warn({ text: "Could not list upscale models." })]));
      return page;
    });

    const pickUp = pickUpJobs(app.api, p, "upscale", (j) => run(j.media, false, j.project_id, j.job_id));
    draw(); watch(); pickUp();
    return app.on(() => { watch(); draw(); pickUp(); });
  },
};
