// Keeping the install alive: update, switch branch, roll back, restart the backend. Every one ends in a restart and a page
// reload, so edits are saved first and a card holds the screen until the server answers again.
import { composer as c } from "../composer/composer.js";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** Cmd+Shift+R from the page: every file this page loaded is fetched again past the browser's copy (which replaces it),
 *  stored copies in Cache Storage are dropped, then the page reloads. `location.reload(true)` only does this in Firefox. */
export async function hardReload({ win = globalThis } = {}) {
  try {
    const urls = new Set([win.location.href, ...(win.performance && win.performance.getEntriesByType ? win.performance.getEntriesByType("resource").map((r) => r.name) : [])]);
    const same = [...urls].filter((u) => { try { return new URL(u, win.location.href).origin === win.location.origin; } catch { return false; } });
    await Promise.race([Promise.all(same.map((u) => win.fetch(u, { cache: "reload" }).then((r) => r.arrayBuffer()).catch(() => null))), new Promise((r) => setTimeout(r, 8000))]);
    if (win.caches && win.caches.keys) await Promise.all((await win.caches.keys()).map((k) => win.caches.delete(k)));
  } catch { /* a plain reload below is still better than none */ }
  try { win.location.reload(true); } catch { win.location.reload(); }
}

/** The open page follows restarts it did not start itself (an update from a terminal, an add-on install, a crash and relaunch):
 *  when the app or the backend it talks to comes back as a new run, the page saves and reloads once. A server that is down says nothing.
 *  A backend connected for the first time, or another one than before, is no restart: the page stays and what depends on it looks again. */
export function watchRestarts({ api, flush, reload = () => hardReload(), every = 4000, timers = { set: (f, ms) => setInterval(f, ms) }, onBlock = null, now = () => Date.now(), giveUp = 180000, onFailed = null, onState = null }) {
  let boot = null, backend = null, where = "", going = false;
  const mem = { active: false, text: "", seen: 0, failed: "" };
  /** The backend installs an add-on or restarts for one: Generate is held with the reason until it answers again as a new run. */
  const follow = (h) => {
    if (!onBlock) return;
    const m = h && h.maintenance, phase = m && m.phase;
    if (phase === "installing") {
      mem.active = true; mem.seen = now();
      mem.text = `${m.message || "The backend is busy installing."}${m.detail ? ` (${m.detail})` : ""}`;
      return onBlock({ text: mem.text });
    }
    if (phase === "failed" && m.error && m.error !== mem.failed) { mem.failed = m.error; if (onFailed) onFailed(m.error); }
    if (mem.active && h && h.backend === "") {            // down while it restarts: still held, and a way out when it takes too long
      if (now() - mem.seen > giveUp) return onBlock({ text: "The backend did not come back after the install. Look for it again in Settings > Backend, or start FunUI again. The Log says what went wrong.", lost: true });
      return onBlock({ text: "The backend is restarting. Generate is back when it is ready." });
    }
    mem.active = false;
    onBlock(null);
  };
  const look = async () => {
    if (going) return;
    let h; try { h = await api.health(); } catch { if (mem.active && now() - mem.seen > giveUp) follow({ backend: "" }); return; }
    if (!h || !h.boot) return;
    if (onState) onState(h.maintenance || null, Boolean(h.addon_restart));
    follow(h);
    const another = Boolean(h.backend) && (h.where || "") !== where;
    if (another) { backend = h.backend; where = h.where || ""; }
    const changed = (boot !== null && h.boot !== boot) || (h.backend && backend && h.backend !== backend);
    if (boot === null) boot = h.boot;
    if (h.backend) backend = backend || h.backend;
    if (!changed) return;
    going = true;
    try { await flush(); } catch { /* the page keeps what it could not save: reload anyway is worse, so stay */ going = false; return; }
    reload();
  };
  look();
  return { look, stop: () => { going = true; }, timer: timers.set(look, every) };
}

const SAID = "funui.restart-notes";        // what a restart has to say, kept until it was read: the page may load again under an open message

export function createMaintenance({ api, flush, setupRunning = () => false }) {
  const tell = (text) => c.toast.warn({ text });
  const unread = (notes) => {
    try {
      if (!notes) return JSON.parse(sessionStorage.getItem(SAID) || "[]");
      if (notes.length) sessionStorage.setItem(SAID, JSON.stringify(notes)); else sessionStorage.removeItem(SAID);
    } catch { /* private mode: they are only shown now */ }
    return notes || [];
  };
  async function read(notes) {
    for (let left = unread(notes); left.length; left = unread(left.slice(1))) await c.modal.dialogue({ title: left[0].title, message: left[0].message, confirmLabel: "OK", cancelLabel: null }).result;
  }

  // -> git status when it is usable, else says why and returns null
  async function status(needClean) {
    let gs;
    try { gs = await api.gitFull(); } catch (err) { return tell(err.message), null; }
    if (!gs || !gs.ok) return tell((gs && gs.detail) || "Git is not available for this install."), null;
    if (needClean && gs.dirty) return tell("Local changes in the FunUI folder: commit or stash them first."), null;
    return gs;
  }
  const ask = (title, message) => c.modal.dialogue({ title, message, confirmLabel: "Go ahead" }).result;
  const keepOrClean = (what) => [
    { id: "keep", label: `${what} and keep`, hint: "Everything on the backend stays: its temporary files and the results made there." },
    { id: "clean", label: `${what} and clean`, hint: "Also deletes the backend's temporary files (unfinished uploads and in-between files) and the results this computer has already. Your media bin stays, and so do results that are not on this computer yet." }];
  /** What a restart does to work that is going on (a render of this app, a LoRA training), or "". */
  const training = async (gs) => {
    const making = gs && gs.making ? " A render, export or clip tool that is still being made is lost: wait for it if you need it." : "";
    try { return making + ((await api.trainRun(1e9)).state === "training" ? " The LoRA training that is going on is paused first: carry it on in the training window afterwards." : ""); } catch { return making; }
  };

  async function reloadWhenBack(card) {
    const start = Date.now();
    await wait(3500);
    for (;;) {
      try { const h = await api.health(); if (h.ok && h.backend !== "") return hardReload(); } catch { /* still down */ }       // the app answers while only the backend is down: wait for the backend too
      try { const b = await api.backend(); if (b.phase === "none" && b.stopped) return hardReload(); } catch { /* still down */ }       // reaching it again was cancelled: nothing more to wait for
      if (Date.now() - start > 90000) card.setText("Still waiting on the backend… it may need a manual restart.");
      await wait(2000);
    }
  }
  async function run(message, action, said) {
    try { await flush(); } catch (err) { return tell(err.message); }
    const text = c.text.md({ text: message });
    const card = c.modal.generic({ title: "Working", size: "sm", closeOnOutside: false, closeOnEsc: false, body: c.region.stack({ gap: "md", children: [c.progress.indeterminate({ label: "Working" }), text] }) });
    card.setText = (t) => text.setText ? text.setText(t) : (text.node.textContent = t);
    try {
      const res = await action(card);
      if (res && res.restarting === false) {       // nothing restarted: say what is true, and stay on the page
        card.close();
        if (res.quiet) return;
        return c.modal.dialogue({ title: "Not restarted", message: `${res.blocked || (said ? said(res) : "Nothing changed.")} ${res.blocked ? "Restart the backend yourself when the generation has finished." : ""}`.trim(), confirmLabel: "OK", cancelLabel: null }).result;
      }
      const bad = res && res.requirements && res.requirements.ran && !res.requirements.ok;
      const needs = res && ((res.backend || {}).needs || res.needs), notes = [];
      if (res && res.stashed) notes.push({ title: "Your changed files were set aside", message: `Files you had changed or added in the FunUI folder stood in the way, so they were set aside first, as "${res.stashed}".\n\nTo get them back, type this in a terminal in the FunUI folder: git stash pop` });
      if (bad) notes.push({ title: "Dependencies failed", message: `${res.requirements.detail || ""}\n\nFunUI was updated, but installing its dependencies failed: it may not load until they are installed by hand. The backend is restarting.` });
      if (res && res.backend && (res.backend.error || res.backend.stashed)) notes.push({ title: res.backend.error ? "Backend not updated" : "The backend's changed files were set aside", message: res.backend.say || String(res.backend.error) });
      if (needs) notes.push({ title: "The backend's dependencies failed", message: `${needs}\n\nThe backend was updated, but some features may not load until its dependencies are installed there by hand.` });
      if (notes.length) await read(notes);
      const line = said ? said(res) : message;
      card.setText(/Restarting the backend/.test(line) ? line : `${line}\nRestarting the backend…`);
    } catch (err) {
      if (action.dropsConnection && !(err && err.status && (err.status < 500 || err.status === 500))) { /* the server went down as it restarted: expected */ } else { card.close(); return tell(err.message); }
    }
    return reloadWhenBack(card);
  }
  // Said after every update, whether or not anything was missing: the check is part of the update, so its result is too.
  const deps = (res) => {
    const q = res && res.requirements;
    if (!q) return "";
    const older = (q.older || []).length ? ` Older than FunUI needs: ${q.older.map(([name, has, wants]) => `${name} ${has} (needs ${wants})`).join(", ")}. It was left alone; the Log has the command that updates it.` : "";
    if (!q.ran) return q.ok === false ? ` Requirements could not be checked: ${String(q.detail || "").split("\n")[0]}` : older || " Requirements: all present.";
    return q.ok ? ` Requirements installed.${older}` : ` Requirement install FAILED: ${String(q.detail || "").split("\n").slice(0, 2).join(" ")}`;
  };

  const far = (r) => `${r && r.stopped_runs ? ` ${r.stopped_runs} running or waiting job(s) were stopped.` : ""}${r && r.backend && r.backend.say ? ` ${r.backend.say}` : ""}`;

  /** "v6.0.0 on stable, commit 1a2b3c4d": what is known of the place a roll back goes to. */
  const place = (t) => `${t.version ? `v${t.version}` : ""}${t.branch ? `${t.version ? " " : ""}on ${t.branch}` : ""}${t.version || t.branch ? ", " : ""}commit ${String(t.commit).slice(0, 8)}`;

  return {
    /** What the last restart had to say and nobody has read: this page loaded again meanwhile. */
    unread: () => read(),
    /** What each action would do right now: {update, branch, rollback, ok} for the cards' hints. */
    async hints() {
      const [gs, far, h] = await Promise.all([api.gitFull().catch(() => null), api.gitBackend ? api.gitBackend().catch(() => null) : null, api.health().catch(() => null)]);
      const noBackend = Boolean(h && h.backend === "");
      if (!gs || !gs.ok) return { ok: false, noBackend, update: "Git unavailable for this install", branch: "Git unavailable for this install", rollback: "Git unavailable for this install" };
      // The backend's own lag counts too: this copy can be up to date while a rented backend still runs older code.
      const nowhere = gs.on_origin !== false ? "" : gs.branch === "HEAD" ? "On a single commit, not on a branch: pick one with Switch branch to get updates" : `origin has no ${gs.branch} branch, so there is nothing to update to: pick another one with Switch branch`;
      const here = gs.fetch_ok === false ? "Could not reach origin: update status unknown" : gs.dirty ? "Local changes - commit first" : gs.behind > 0 ? `${gs.behind} commit(s) behind origin/${gs.branch}` : nowhere || `origin/${gs.branch} up to date`;
      const there = far && far.behind && !gs.dirty ? ` · Update available for the backend: ${far.say}` : "";
      return { ok: true, noBackend, backendBehind: Boolean(there), updateAvailable: Boolean(there || (gs.fetch_ok !== false && !gs.dirty && gs.behind > 0)),
        update: gs.behind > 0 || !there ? `${here}${there}` : `Update available for the backend: ${far.say} (this app: ${gs.fetch_ok === false ? "origin could not be reached" : nowhere || `origin/${gs.branch} up to date`})`,
        branch: `On ${gs.branch}${gs.dirty ? " · local changes - commit first" : " · pick another"}`,
        rollbackOk: Boolean(gs.rollback_target),
        rollback: gs.rollback_target ? `Undo the last update: back to ${place(gs.rollback_target)}` : "Nothing to undo yet" };
    },
    async update() {
      if (setupRunning()) return tell("Wait for backend setup to finish first.");
      const gs = await status(false); if (!gs) return;
      const branch = gs.branch || "stable";
      // Local changes stop the code from moving, not the packages: the requirements check still runs, on its own.
      if (gs.dirty) {
        if (!(await ask("Check requirements", "FunUI has local changes, so the code cannot be updated. Check this install's requirements and install any that are missing?"))) return;
        return run("Checking requirements…", async () => ({ restarting: false, requirements: await api.requirements() }), (r) => deps({ requirements: r.requirements }) || "Every requirement is present.");
      }
      const about = `Pull the latest "${branch}" from origin, check requirements and install any that are missing, then restart FunUI and the backend, always. A generation still running and any waiting ones are stopped.${await training(gs)}${gs.behind > 0 ? ` ${gs.behind} commit(s) available.` : ""}`;
      let mode = "keep";
      const alone = await Promise.resolve().then(() => api.health()).then((h) => h.backend === "", () => false);      // no backend: nothing there to keep or clean
      if (alone) { if (!(await ask("Update", about))) return; } else {
        mode = await c.modal.choice({ title: "Update", subtitle: about, items: [...keepOrClean("Update"), { id: "cancel", label: "Cancel" }] }).result;
        if (!mode || mode === "cancel") return;
      }
      // Requirements first and on their own, so a failed pull (no network, a refused merge) does not skip them.
      const action = async (card) => {
        let requirements; try { requirements = await api.requirements(); } catch (err) { requirements = { ran: false, ok: false, detail: err.message }; }
        card.setText(`Pulling origin/${branch} and checking what it needs…`);
        const res = await api.git("update", { branch, mode }), after = res.requirements;      // the new code's own needs, checked after the pull: they count when there is something to say
        return { ...res, requirements: after && (after.ran || after.ok === false || (after.older || []).length) ? after : requirements };
      };
      return run("Checking requirements…", action, (r) => `${r.updated ? `Updated ${r.before} → ${r.after}.` : r.on_origin === false ? `${r.output} Restarting anyway.` : "Already up to date, restarting anyway."}${deps(r)}${far(r)}`);
    },
    async switchBranch() {
      if (setupRunning()) return tell("Wait for backend setup to finish first.");
      const gs = await status(true); if (!gs) return;
      if (!(gs.branches || []).length) return tell("No git branches found.");
      const branch = await c.modal.choice({ title: "Switch FunUI branch", items: gs.branches.map((b) => ({ id: b, label: b, hint: b === gs.branch ? "current" : "" })) }).result;
      if (!branch || branch === gs.branch) return;
      if (!(await ask("Switch branch", `Switch to "${branch}", pull from origin, and restart FunUI and the backend, always. A generation still running and any waiting ones are stopped.${await training(gs)}`))) return;
      return run(`Switching to ${branch}…`, () => api.git("checkout", { branch }), (r) => `On ${branch}${r.updated ? ` (${r.before} → ${r.after})` : ", already up to date"}.${deps(r)}${far(r)}`);
    },
    async rollback() {
      if (setupRunning()) return tell("Wait for backend setup to finish first.");
      const gs = await status(true); if (!gs) return;
      const target = gs.rollback_target;
      if (!target) return tell("Nothing to roll back to - no update of this branch on record.");
      if (!(await ask("Roll back", `Roll back to ${place(target)}${target.subject ? ` ("${target.subject}")` : ""}? If that update changed requirements.txt, dependencies are not reinstalled: run pip by hand afterwards if things do not load. FunUI and the backend restart, always, and a generation still running and any waiting ones are stopped.${await training(gs)}`))) return;
      return run(`Rolling back to ${place(target)}…`, () => api.git("rollback"), (r) => `Rolled back ${r.before} → ${r.after}.${far(r)}`);
    },
    /** Switch torch to the newest CUDA build of the same versions that this card's driver can run, then restart. `why` is the warning that offered it. */
    async cuda13(why) {
      let plan = null; try { plan = await api.torchPlan(); } catch { /* the plan could not be asked: the switch decides for itself */ }
      if (plan && !plan.tag) return tell(plan.why || "There is no better torch build to switch to.");
      const risk = plan && plan.at_risk && plan.at_risk.length ? `\n\nBuilt for the current torch or CUDA and possibly in need of a reinstall afterwards: ${plan.at_risk.join(", ")}.` : "";
      const head = plan ? `${plan.why}\nNow: torch ${plan.version}+${plan.current || "?"}.` : (why || "");
      if (!(await ask("Switch torch to a newer CUDA build", `${head}${risk}\n\nDownload that build of the same torch, torchvision and torchaudio versions (several GB), install it, check it imports, and restart the backend. If it fails, the old build is put back. This can take 10+ minutes.`.trim()))) return;
      // Keep checking until the operation reports a result or the server restarts.
      const action = async (card) => {
        await api.torchSwap(plan && plan.tag);
        for (;;) {
          await wait(1000);
          let s; try { s = await api.torchSwapState(); } catch { continue; }         // down while restarting: keep asking
          if (s.step) card.setText(s.step);
          if (s.result) return s.result.installed === false ? { restarting: false, message: s.result.message || "The torch switch failed; the old build is still in place." } : s.result;
          if (!s.running) return { restarting: true };
        }
      };
      return run("Switching torch…", action, (r) => r.message || "");
    },
    /** The connected backend runs other code than this app. Only after a yes: it moves to this app's branch and commit and restarts once. `say` is what differs. */
    async alignBackend(say) {
      if (setupRunning()) return tell("Wait for backend setup to finish first.");
      if (!(await ask("Switch the backend's code", `${say || "The backend runs other code than this app."}\n\nSwitch it to this app's branch and commit and restart it? It is down for a minute. If a generation is running there, nothing changes.`))) return;
      const action = async () => {
        const got = await api.gitBackendSwitch();
        return got.restarting ? { restarting: true, ...got } : { restarting: false, ...got, blocked: got.blocked ? got.say : "" };
      };
      action.dropsConnection = true;
      return run("Switching the backend's code…", action, (r) => r.say || "");
    },
    async restart() {
      if (setupRunning()) return tell("Wait for backend setup to finish first.");
      try {
        const health = await api.health();
        if (health && health.maintenance && health.maintenance.phase === "installing") {
          return tell("Wait for the add-on install to finish before restarting the backend.");
        }
      } catch { /* the restart request remains the final authority if status is unavailable */ }
      let waiting = []; try { waiting = (await api.addons()).filter((a) => a.state === "pending").map((a) => a.title); } catch { /* not knowing is not a reason to refuse */ }
      const installs = waiting.length ? `\n\nOn the way up it will also download and install: ${waiting.join(", ")}. That can take a few minutes more.` : "";
      const how = await c.modal.choice({ title: "Restart backend", subtitle: `The server is down for 10-40 s. This page reloads when it is back.${installs}`, items: [
        ...keepOrClean("Restart"), { id: "cancel", label: "Cancel" }] }).result;
      if (!how || how === "cancel") return;
      const action = async () => {
        let drop = false;
        for (;;) {
          try { return await api.git("restart", { mode: how, ...(drop ? { drop_queue: true } : {}) }); }
          catch (err) {
            if (drop || !(err && err.status === 409 && err.body && err.body.busy)) throw err;      // only "busy" is asked about
            const stop = await c.modal.dialogue({ title: "The backend is busy", message: "The backend did not restart because it is busy or not answering. Forcing it stops whatever it is doing and loses a running generation. Or wait, and restart when it has finished.", confirmLabel: "Stop the run and restart", cancelLabel: "Wait" }).result;
            if (!stop) return { restarting: false, quiet: true };
            drop = true;
          }
        }
      };
      action.dropsConnection = true;
      return run("Restarting the backend…", action);
    },
  };
}
