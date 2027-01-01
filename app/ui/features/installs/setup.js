import { composer as c } from "../../composer/composer.js";

const HIDE_NOTICE = "funui_backend_setup_hidden";
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Wait for an asynchronous install or download to reach a terminal state.
async function until(read, pending) {
  const end = Date.now() + 30 * 60 * 1000;
  while (Date.now() < end) {
    const state = await read();
    if (!pending(state)) return state;
    await wait(1500);
  }
  throw new Error("The operation is still running. Check its progress before restarting.");
}

// A read that fails once or twice while the backend is busy installing is asked again, not counted as a failed install.
async function retried(read, tries = 4) {
  for (let i = 1; ; i++) {
    try { return await read(); } catch (err) { if (i >= tries) throw err; await wait(1000); }
  }
}

export function backendSetupNotice(app) {
  let entry = null, connected = false, stopped = false, dismissed = false, hidden = false;
  try { hidden = localStorage.getItem(HIDE_NOTICE) === "1"; } catch { /* Storage may be unavailable. */ }
  app.installs.openBackendSetup = open;
  const notice = () => {
    if (entry || dismissed || hidden || !connected) return;
    entry = c.notice.post({ id: "backend-setup", tone: "info", title: "Backend setup",
      text: "Check the connected backend for files, modules and updates used by this project.",
      action: c.toolbar.default({ items: [
        c.button.sm({ label: "Check backend…", tone: "primary", onClick: open }),
        c.button.sm({ label: "Don’t show again", tone: "ghost", onClick: () => {
          hidden = true;
          try { localStorage.setItem(HIDE_NOTICE, "1"); } catch { /* Hidden for this session. */ }
          entry?.remove();
        } }),
      ] }),
      onClose: () => { entry = null; dismissed = true; } });
  };
  const checkConnection = async () => {
    try {
      const status = await app.api.backend();
      if (stopped) return;
      const now = status.phase === "connected";
      if (!now && connected) { if (entry) entry.remove(); entry = null; dismissed = false; }
      connected = now;
      notice();
    } catch { /* retry when the client answers */ }
  };

  /** Connection speed: measured only when asked, and said in the row itself. */
  function speedRow() {
    const said = c.hint.default({ text: "" });
    const button = c.button.sm({ label: "Test", tone: "ghost", onClick: async () => {
      button.setDisabled(true);
      said.setText("Starting…");
      try {
        await app.api.speedTest();
        const end = await until(() => retried(async () => { const s = await app.api.speedTestState(); if (s.state === "running") said.setText(`${s.doing}…`); return s; }), (s) => s.state === "running");
        said.setText(end.say);
      } catch (err) { said.setText(`Could not test: ${err.message}`); }
      button.setDisabled(false);
    } });
    return c.inset.group({ rows: [c.settingsRow.default({ label: "Connection speed", hint: "Sends random files to the backend and fetches them back. Up to a minute on a slow line.", control: button }), said] });
  }

  async function open() {
    const body = c.region.stack({ gap: "md" });
    body.set([c.hint.busy({ text: "Checking the backend…" })]);
    const win = c.modal.stacked({ title: "Check backend", size: "md", sheet: true, body });
    try {
      await app.pipeline.ensureLoaded();
      const [addons, lag, veda, encoding] = await Promise.all([
        app.api.addons(true), app.api.gitBackend(), app.api.vedaState().catch(() => null), Promise.resolve().then(() => app.api.videoEncoding()).catch(() => null),
      ]);
      // An older backend answers with every check it has, none marked: those are not shown here.
      const broken = (encoding?.rows || []).filter((r) => r.area === "video" && r.level !== "ok");
      const wanted = app.project.pref("addons", []) || [];
      const normalized = wanted.map((id) => id === "nvidia_vsr" || id === "nvidia_framegen" ? "nvidia_rtx" : id);
      const items = addons.filter((a) => normalized.includes(a.id) && ["available", "disabled"].includes(a.state))
        .map((a) => ({ id: `addon:${a.id}`, title: `Install or enable ${a.title}`, kind: "addon", value: a.id, selected: true }));
      const settings = app.pipeline.currentValues() || {};
      if (settings.sla?.enabled && settings.sla.method === "veda" && veda) {
        for (const model of veda.models || []) if (model.state === "absent" || model.state === "error") {
          items.push({ id: `veda:${model.id}`, title: `Download Veda ${model.title}`, kind: "veda", value: model.id, selected: true, hint: `${Math.round(model.size / 1048576)} MB. ${model.hint || ""}` });
        }
      }
      for (const r of broken) if (r.fix) items.push({ id: `fix:${r.fix}`, kind: "encoder", value: r.fix, selected: true,
        title: r.fix === "ffmpeg" ? "Fix: install ffmpeg" : "Fix: install NVIDIA's video encoder library",
        hint: r.fix === "ffmpeg" ? "Installed with the machine's package manager." : "About 400 MB from NVIDIA, for your driver version. If the host blocks the encoder, it is removed again." });
      if (lag?.behind) items.push({ id: "update", title: "Update backend to this app's version", kind: "update", selected: true, hint: lag.say });
      const rows = items.map((item) => c.toggle.default({ label: item.title, hint: item.hint || "", checked: true, onChange: (value) => { item.selected = value; } }));
      if (items.some((item) => item.kind === "veda")) rows.push(c.settingsRow.default({ label: `Downloading accepts the ${veda.license.name}`,
        hint: "Review the licence before downloading.", control: c.button.sm({ label: "Read licence", tone: "ghost", onClick: () => app.dom.openTab(veda.license.url) }) }));
      const notes = broken.map((r) => c.banner.warn({ text: r.text }));
      const found = rows.length ? [c.inset.group({ rows })] : notes.length ? [] : [c.hint.default({ text: "No missing project modules, managed files, video encoding files or backend update found." })];
      body.set([...notes, ...found, ...(app.api.speedTest ? [speedRow()] : [])]);
      win.setFooter({ actions: [c.button.sm({ label: "Close", tone: "ghost", onClick: () => win.close() }),
        ...(items.length ? [c.button.sm({ label: "Apply selected", tone: "primary", onClick: () => { win.close(); run(items.filter((item) => item.selected)); } })] : [])] });
    } catch (err) {
      body.set([c.hint.default({ text: `Could not check the backend: ${err.message}` })]);
      win.setFooter({ actions: [c.button.sm({ label: "Close", onClick: () => win.close() })] });
    }
  }

  async function run(items) {
    if (!items.length || app.installs.setupRunning) return;
    app.installs.setupRunning = true;
    const failures = [], finished = [];
    const progress = c.notice.post({ id: "backend-setup-progress", tone: "info", title: "Preparing backend", text: "Starting selected actions…" });
    const say = (text) => progress.update({ title: "Preparing backend", text });
    try {
      // The update endpoint restarts the backend, so it must run after every install and download.
      for (const item of items.filter((x) => x.kind !== "update")) {
        say(item.title);
        try {
          if (item.kind === "addon") {
            await app.api.setAddon(item.value, true);
            const result = await until(() => retried(() => app.api.addons(true)), (list) => list.some((a) => a.installing || (a.id === item.value && a.installing == null && a.state === "pending")));
            const state = result.find((a) => a.id === item.value);
            const health = await retried(() => app.api.health());
            const installed = ["installed", "disabled", "restart_required"].includes(state?.state) || (health?.maintenance?.finished || []).includes(item.title.replace("Install or enable ", ""));
            if (!state || state.failed || !installed) throw new Error(state?.failed || "Installation did not finish successfully.");
          } else if (item.kind === "encoder") {
            await app.api.encoderFix(item.value);
            const read = async () => { const s = await app.api.encoderFixState(); if (s.doing && s.state === "running") say(`${item.title}\n${s.doing}`); return s; };
            const state = await until(() => retried(read), (s) => s.state === "running");
            if (state.state !== "done") throw new Error(state.say || "It could not be installed.");
          } else {
            await app.api.vedaDownload(item.value);
            const state = await until(() => retried(() => app.api.vedaState()), (s) => (s.models || []).some((m) => m.id === item.value && m.state === "downloading"));
            const model = (state.models || []).find((m) => m.id === item.value);
            if (!model || model.state !== "ready") throw new Error(model?.error || "Download did not finish successfully.");
          }
          finished.push(item.title);
        } catch (err) { failures.push(`${item.title}: ${err.message}`); }
      }
      let safeToRestart = false;
      const wantsVeda = items.some((item) => item.kind === "veda");
      const readOnce = async () => {
        // A Veda state that cannot be read only matters when a Veda download was asked for; a health read that fails once is retried.
        const files = await app.api.vedaState().catch((err) => { if (wantsVeda) throw err; return { models: [] }; });
        let health = null, last = null;
        for (let i = 0; i < 4 && !health; i++) {
          try { health = await app.api.health(); } catch (err) { last = err; await wait(1000); }
        }
        if (!health) failures.push(`The backend did not answer a state check (${last?.message || "no answer"}); the update below asks the backend, which refuses while an install runs.`);
        return { health, files };
      };
      try {
        await until(readOnce, ({ health, files }) => health?.maintenance?.phase === "installing" || (files.models || []).some((m) => m.state === "downloading"));
        safeToRestart = true;
      } catch (err) { failures.push(`Could not confirm that all operations finished: ${err.message}`); }
      const update = items.some((item) => item.kind === "update");
      const report = () => progress.update({ title: failures.length ? "Backend setup finished with errors" : "Backend setup finished",
        tone: failures.length ? "warn" : "info", text: [...finished, ...failures].join("\n") || "Nothing changed." });
      report();
      const fixed = items.filter((x) => x.kind === "encoder").map((x) => x.title);          // these work at once: no restart
      if (!safeToRestart || (!update && !finished.some((title) => !fixed.includes(title)))) return;
      app.installs.prompted = true;
      if (update) {
        const details = failures.length ? `${failures.join("\n")}\n\n` : "";
        if (!await c.modal.dialogue({ title: failures.length ? "Some actions failed" : "Backend update ready",
          message: `${details}Update and restart the backend now?`, confirmLabel: "Update and restart", cancelLabel: "Later" }).result) return;
        say("Updating backend…");
        let restarted = false;
        try {
          const result = await app.api.gitBackendSwitch();
          if (result.blocked || result.confirmed === false) throw new Error(result.say || "The backend could not be updated.");
          if (result.restarting) { finished.push("Backend updated"); restarted = true; }
        } catch (err) { failures.push(`Backend update: ${err.message}`); }
        report();
        // The backend already ran this app's code, so the update restarted nothing: what was installed still needs the restart to count.
        if (!restarted && !failures.length && finished.length) { app.installs.setupRunning = false; await app.maintenance.restart(); }
      } else {
        app.installs.setupRunning = false;
        await app.maintenance.restart();
      }
    } finally { app.installs.setupRunning = false; }
  }

  checkConnection();
  const timer = setInterval(checkConnection, 5000);
  if (timer.unref) timer.unref();
  return () => {
    stopped = true;
    clearInterval(timer);
    if (entry) entry.remove();
    if (app.installs.openBackendSetup === open) delete app.installs.openBackendSetup;
  };
}
