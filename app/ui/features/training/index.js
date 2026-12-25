// "Training": make a LoRA from your own media and rated results. An add-on (Settings ▸ Models & Pipeline); the window is absent until it is on.
// Four steps in one window: Data (optional), Tags, Train, Results. A training set is saved, so each step can be left and come back to.
import { composer as c } from "../../composer/composer.js";
import { dataStep } from "./data.js";
import { applyTagging, tagsStep } from "./tags.js";
import { footNote, monitor, notice, settingsOf, trainStep } from "./train.js";
import { resultsStep } from "./results.js";
import { makeSession, nameOfItem, runIsOpen, srcKey } from "./state.js";
import { scrollParent } from "../../shell/chatkit.js";
import { binFile, binVideo, wantCopy } from "../../shell/binvideo.js";

const VIDEO = /\.(mp4|webm|mov|mkv)$/i;

const TABS = [{ value: "data" }, { value: "tags" }, { value: "train" }, { value: "results" }];      // the steps, in order: Back and Next walk them
const STEPS = {
  data: { title: "Pick what to learn from", sub: "Drop pictures and clips, choose from your Bin, or take results you rated. A set you filled earlier can go straight on; an empty one cannot be trained." },
  tags: { title: "Describe each one", sub: "The words under each picture are what the LoRA learns to connect with it. Fix them by hand, or let the tagger suggest." },
  train: { title: "Train the LoRA", sub: "Choose how thorough it should be and press Start. Progress and previews appear in Results." },
  results: { title: "Results", sub: "Watch the training, look at the previews and download a LoRA, the final one or any step." },
};
const POLL = 1000;
const QUEUE_WAIT = 60000;
const BUSY_WAIT = 1000;
const GONE_AFTER = 5;                              // so many answers in a row without the run, from a backend that does answer: it restarted

const smooth = (values) => {                       // a gentle moving average, so the trend shows through a noisy loss
  const w = Math.max(3, Math.round(values.length / 40)), out = [];
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) { sum += values[i]; if (i >= w) sum -= values[i - w]; out.push(sum / Math.min(i + 1, w)); }
  return out;
};

export default {
  id: "training",
  mount: "timeline.status",
  needs: ["api", "dom", "pipeline", "project", "generate"],
  setup({ host, app }) {
    const api = app.api;
    const session = makeSession(api);
    const ui = {
      tab: "data", openBin: false, openRated: false, clips: {}, picked: new Set(), ratedPicked: new Set(), bin: [], rated: { results: [], counts: {} }, ratedKind: "liked", include: ["main"], selected: new Set(), filter: "all", tag: "", limit: 48,
      tagger: { id: "wd_vit_v3", list: [], job: null, general: 0.35, limit: 0, characters: false, mode: "add", scope: "untagged" },
      advanced: false, runs: [], chosenRun: "", record: null,
      run: { shown: false, active: false, state: "idle", loss: [], times: [], stepSeconds: null, lastStep: null, smooth: [], step: 0, total: 0, elapsed: 0, message: "", error: "", lora: "", before: "", runId: "", set: "", paused: null },
      previews: [], holdPause: false, awaitStart: false, peek: (item) => peek(item),
      pause: () => pause(), resume: () => launch(ui.run.runId), restore: (id, set) => { ui.run.loss = []; ui.run.times = []; ui.run.runId = id; ui.run.set = set || ""; ui.record = null; return launch(id); }, previewNow: () => previewNow(),
      monitorBox: null, redraw: () => draw(), pollTaggers: () => pollTaggers(true), loadRecord: (id) => loadRecord(id), loadRuns: () => loadRuns(),
      start: () => start(), stop: () => stop(), loadBin: () => loadBin(),
      /** Ask for the frame counts of clips not known yet; `then` runs when new numbers arrived. */
      async needClips(srcs, then) {
        const fresh = srcs.filter((x) => !(srcKey(x) in ui.clips));
        if (!fresh.length) return;
        fresh.forEach((x) => { ui.clips[srcKey(x)] = null; });
        try { Object.assign(ui.clips, (await api.trainClips(fresh)).clips || {}); } catch { fresh.forEach((x) => { delete ui.clips[srcKey(x)]; }); return; }
        if (then) then();
      },
    };
    let foot = () => {};
    let win = null, body = null, timers = [], offSession = null, tagPoll = null, runPoll = null, takingTags = false, removed = false;

    const button = c.button.sm({ icon: "graduation", label: "Training", tone: "neutral", title: "Make a LoRA from your media and rated results", onClick: () => (win ? win.close() : open()) });
    button.node.hidden = true;
    host.append(button.node);
    // A run this tab was following is followed again after a reload: its previews are made from here, whether or not the window is open. Another tab does not
    // take it over by itself, or two would make the same preview.
    const MINE = "fp.training.mine";
    const following = () => { try { return sessionStorage.getItem(MINE) || ""; } catch { return ""; } };
    const pickUp = async () => {
      if (!following()) return;
      while (!removed && !(app.project && app.project.project)) await new Promise((r) => setTimeout(r, POLL));      // a preview needs the open project and its pipeline
      const ready = app.pipeline.readyToRun || app.pipeline.settled;
      if (ready) await ready();
      if (removed || win || ui.run.shown) return;
      const snap = await api.trainRun(0);
      if (snap.run && snap.run === following() && !removed && !win && !ui.run.shown) await resume();
    };
    const offered = () => api.trainState().then((s) => { if (!removed) button.node.hidden = !(s && s.enabled); }).catch(() => {});
    offered();
    pickUp().catch(() => {});
    const offBackend = app.on((what) => { if (what === "backend" || what === "installs") offered(); });       // the add-on is the backend's: another one may have it, or not

    const peek = (item) => {
      const s = item.src;
      const film = item.media_kind === "video", src = s.kind === "bin" ? (film ? binVideo : binFile)(s.id) : `/view?filename=${encodeURIComponent(s.filename)}&subfolder=${encodeURIComponent(s.subfolder || "")}&type=${encodeURIComponent(s.type || "output")}`;
      const viewer = c.viewer.media({ src, kind: film ? "video" : "image", onError: () => { if (film && s.kind === "bin" && wantCopy(s.id)) viewer.setSource(binVideo(s.id), "video"); } });
      const m = c.modal.generic({ title: nameOfItem(item), body: viewer, onClose: () => viewer.destroy && viewer.destroy() });
      return m;
    };

    // --- the steps
    const steps = {
      data: () => dataStep({ app, session, go, ui }),
      tags: () => tagsStep({ app, session, go, ui, peek }),
      train: () => trainStep({ app, session, go, ui }),
      results: () => resultsStep({ app, ui }),
    };
    function go(tab) { if (tab !== "data" && tab !== "results" && !(tab === "train" && runIsOpen(ui.run)) && !((session.doc || {}).items || []).length) tab = "data"; const moved = tab !== ui.tab; ui.tab = tab; if (tab === "results") loadRuns(); draw(); if (moved) toTop(); }
    const toTop = () => { const sc = win && scrollParent(body.node); if (sc) sc.scrollTop = 0; };          // a step begins at its title
    function draw() {
      if (!win) return;
      const note = session.error ? c.inlineError.default({ text: session.error }) : null;
      const info = STEPS[ui.tab], order = TABS.map((t) => t.value), at = order.indexOf(ui.tab);
      const ready = ((session.doc || {}).items || []).length > 0;         // nothing to learn from: no way on to training
      body.set([c.region.stack({ gap: "sm", children: [c.label.section({ text: `${at + 1} / ${order.length} · ${info.title}` }), c.hint.default({ text: info.sub })] }), note, steps[ui.tab]()].filter(Boolean));
      const results = (ui.tab === "data" || ui.tab === "train") ? c.button.sm({ label: "See results", tone: "ghost", title: "Earlier runs, the live graph and downloads", onClick: () => go("results") }) : null;
      const back = ui.tab === "results" ? c.button.sm({ label: "Back to training", tone: "ghost", onClick: () => go("train") })      // a run carries on while another set is made or tags are fixed
        : at ? c.button.sm({ label: "Back", tone: "ghost", onClick: () => go(order[at - 1]) }) : null;
      const skip = ui.tab === "data" ? c.button.sm({ label: "Skip to training", tone: "ghost", disabled: !ready && !runIsOpen(ui.run), title: ready || runIsOpen(ui.run) ? "" : "Add pictures or clips to the set first", onClick: () => go("train") }) : null;
      const next = ui.tab === "data" ? c.button.sm({ label: "Next: tags", tone: "primary", disabled: !ready, title: ready ? "" : "Add pictures or clips to the set first", onClick: () => go("tags") })
        : ui.tab === "tags" ? c.button.sm({ label: "Next: train", tone: "primary", disabled: !ready, onClick: () => go("train") }) : null;
      const elsewhere = ui.tab === "results" ? [c.button.sm({ label: "Prepare a set", tone: "ghost", title: "Make or fill a set; a training going on carries on", onClick: () => go("data") }),
        c.button.sm({ label: "Fix tags", tone: "ghost", title: "Correct the captions; a training going on carries on", onClick: () => go("tags") })] : [];
      // Where to go stands at the left, what this step does at the right: a control that comes or goes moves none of the others.
      const ways = [back, results, ...elsewhere, skip].filter(Boolean);
      foot = () => win && win.setFooter({ start: ways, actions: [next, ...(ui.tab === "train" && ui.controls ? ui.controls() : [])].filter(Boolean), note: ui.tab === "train" ? footNote(ui) : "" });
      foot();
    }

    // --- the Bin and rated results, read when the window opens
    async function loadBin() { try { ui.bin = (await api.media()).media || []; } catch { ui.bin = []; } }
    async function loadSources() {
      await loadBin();
      try { ui.rated = await api.trainRated(ui.include); } catch { ui.rated = { results: [], counts: {} }; }
      draw();
    }
    async function loadRuns() { try { ui.runs = await api.trainRuns(); } catch { ui.runs = []; } if (ui.runs.length) loadRecord(ui.chosenRun || ui.runs[0].run); }
    async function loadRecord(id) { try { ui.record = await api.trainRunRecord(id); ui.askedRecord = ""; } catch { ui.record = null; } if (ui.tab === "results") draw(); }

    // --- tagger downloads and the tagging job
    async function pollTaggers(fast) {
      clearTimeout(tagPoll);
      let again = false;
      try {
        const d = await api.trainTaggers();
        ui.tagger.list = d.taggers || [];
        const was = ui.tagger.job && ui.tagger.job.state;
        const job = await api.trainAutotagState();
        ui.tagger.job = job;
        const stopped = job.state === "cancelled";
        if ((job.state === "done" || (stopped && Object.keys(job.results || {}).length)) && !job.taken && !takingTags) {          // also one that ended while this window was closed; one that was stopped gives what it had made
          takingTags = true;
          try {
            const n = await applyTagging(session, job);
            c.toast.info({ text: `${stopped ? "Tagging was stopped. " : ""}Tagged ${n} item${n === 1 ? "" : "s"}${job.set && job.set !== session.name ? ` of ${job.set}` : ""}.${(job.problems || []).length ? ` ${job.problems.length} could not be read: the Tags step says which.` : ""}` });
            await api.trainAutotagTaken().catch(() => {});
          } catch (err) {
            const gone = err.status === 404;                  // the set was deleted: there is no place left for them
            c.notice.post({ id: "tagging-kept", tone: "danger", title: `The tags could not be put into ${job.set}`, text: `${err.message}${gone ? "" : " (They are kept: open Training again to put them in.)"}` });
            if (gone) await api.trainAutotagTaken().catch(() => {});
          } finally { takingTags = false; }
        } else if (was === "running" && job.state === "error") c.notice.post({ id: "tagging-failed", tone: "danger", title: "Tagging failed", text: job.error });
        again = job.state === "running" || ui.tagger.list.some((t) => t.state === "downloading");
      } catch { again = Boolean((ui.tagger.job && ui.tagger.job.state === "running") || (ui.tagger.list || []).some((t) => t.state === "downloading")); }       // the page shows what it had, and asks again when something was under way
      if (win && ui.tab === "tags") draw();
      if (win && (again || fast === true)) tagPoll = setTimeout(() => pollTaggers(again ? undefined : false), again ? POLL : POLL * 2);
    }

    // --- a run
    const setRun = (patch) => { Object.assign(ui.run, patch); if (patch.runId) try { sessionStorage.setItem(MINE, patch.runId); } catch { /* private mode */ } };
    const start = () => launch("");
    async function launch(resumeId) {
      if (ui.launching) return;                       // one request to the backend at a time: a second one queues a run that finds the first already over
      ui.launching = true;
      try { await launchRun(resumeId); } finally { ui.launching = false; }
    }
    /** The set a run learns from: another one may be open on screen by now. */
    async function setOf(name) {
      if (!name || name === session.name) return session.doc;
      try { return await api.trainSet(name); } catch { throw new Error(`The set "${name}" this training learns from cannot be read any more, so it cannot carry on.`); }
    }
    async function launchRun(resumeId) {
      const was = { ...ui.run };                      // what a run that cannot be carried on goes back to: paused, or ended with its reason
      const notBegun = (why) => {
        if (!resumeId) setRun({ shown: true, active: false, state: "error", error: why, message: "" });
        else {
          setRun({ ...was, active: false, error: was.shown ? why : "", message: "" });
          if (was.state !== "paused") { c.toast.warn({ text: `The training was not carried on: ${why}` }); loadRecord(resumeId); }
        }
        draw();
      };
      const from = (resumeId && ui.run.set) || session.name;
      let doc;
      try { await session.stored(); doc = await setOf(from); } catch (err) { notBegun(err.message); return; }
      if (!doc) return;
      const settings = settingsOf(doc);
      delete settings.preview_strength;               // used by the previews only
      settings.trigger = doc.trigger || "";
      settings.postfix = doc.postfix || "";
      if (resumeId) settings.resume = resumeId;
      else { ui.previews = []; settings.resume = ""; }
      ui.holdPause = false;
      held("");
      setRun(resumeId ? { shown: true, active: true, state: "queued", message: "Carrying on. The models load again first.", error: "", paused: null }
        : { shown: true, active: true, state: "queued", loss: [], times: [], stepSeconds: null, lastStep: null, smooth: [], step: 0, total: settings.steps, elapsed: 0, message: "Checking the pipeline", error: "", lora: "", runId: "", set: from, paused: null });
      draw();
      let before = "";
      ui.staleStarted = 0;
      try {
        const last = await api.trainRun(0);
        if (!resumeId && (last.state === "paused" || last.state === "training")) {      // begun in another window: this one takes it over instead of sending a set that would be refused
          setRun({ shown: false, active: false, state: "idle", message: "" });
          await resume();
          draw();
          c.toast.warn({ text: last.state === "paused" ? "Another training is paused. Carry it on, or stop it before a new one starts." : "A training is going on already. Wait for it, or stop it first." });
          return;
        }
        if (resumeId) ui.staleStarted = last.started || 0;      // a failed or stopped run being restored still shows as the current record until the new one begins
        else before = last.run || "";
      } catch { /* first run */ }
      try {
        const plan = await api.trainPlan(from, app.pipeline.slots(), settings);
        if (plan.problems && plan.problems.length) throw new Error(plan.problems.join("; "));
        const left = plan.request.left_out || [];
        if (left.length) c.toast.warn({ text: `Left out of the training: ${left.slice(0, 3).join("; ")}${left.length > 3 ? `; and ${left.length - 3} more` : ""}` });
        setRun({ message: resumeId ? "Sent to the backend. It loads the models again, which can take a while." : "Sent to the backend. It loads the models first, which can take a while." });
        draw();
        await api.trainStart(plan.request);
      } catch (err) { notBegun(err.message); return; }
      ui.before = before;
      ui.awaitStart = Boolean(resumeId);              // until the new run begins, the record still shows the pause it is carrying on from
      watch();
    }
    function refreshLive() {                          // the graph lives in Results, a short notice in Train
      if (!ui.monitorBox) return;
      if (ui.tab === "results") ui.monitorBox.set([monitor(ui)].filter(Boolean));
      else if (ui.tab === "train") { const said = notice(ui, go); ui.monitorBox.set([said].filter(Boolean)); ui.monitorBox.node.hidden = !said; foot(); }
    }
    function watch() {
      clearTimeout(runPoll);
      let gone = 0;
      const queuedAt = Date.now(), mine = (ui.watching = (ui.watching || 0) + 1);      // one loop at a time: an older one still waiting on the server stops when it hears back
      const tick = async () => {
        if (!ui.run.active || mine !== ui.watching) return;
        if (ui.run.state === "queued" && Date.now() - queuedAt > QUEUE_WAIT && !ui.run.message.includes("log")) {
          setRun({ message: "The backend has not started the run yet. It may be busy with another job or loading models; if this stays, look at the backend log." });
          refreshLive();
        }
        let snap = null;
        try { snap = await api.trainRun(ui.run.loss.length); } catch { /* try again */ }
        if (mine !== ui.watching) return;
        if (snap && ui.run.state === "previewing") { runPoll = setTimeout(tick, POLL); return; }      // the pause is being dealt with: its snapshot must not set the state back to paused
        // A backend that answers and knows of no run any more has restarted. One that is not connected says nothing about the run.
        gone = snap && ui.run.state === "training" && !snap.run && snap.state === "idle" && !snap.no_backend ? gone + 1 : 0;
        if (gone >= GONE_AFTER) {
          setRun({ active: false, state: "error", message: "", error: "The backend restarted, so this training ended there. Restore and continue in Results carries on from the last saved state, when there is one." });
          draw();
          loadRuns();
          loadRecord(ui.run.runId);
          return;
        }
        if (snap && snap.run && snap.run !== ui.before && !(ui.awaitStart && (ui.staleStarted ? snap.started === ui.staleStarted : snap.state === "paused"))) {
          ui.awaitStart = false;
          const times = snap.loss_from === ui.run.loss.length ? ui.run.times.concat(snap.times || []) : ui.run.times;
          const loss = snap.loss_from === ui.run.loss.length ? ui.run.loss.concat(snap.loss) : ui.run.loss;
          setRun({ times, stepSeconds: snap.step_seconds, lastStep: snap.last_step_seconds, state: snap.state, step: snap.step, total: snap.total || ui.run.total, elapsed: snap.elapsed, message: snap.message, loss, smooth: smooth(loss), error: snap.error || "", lora: snap.lora || "", runId: snap.run, set: snap.set || ui.run.set, paused: snap.paused || null });
          if (snap.state === "paused") {
            setRun({ active: false });
            draw();
            if (snap.paused && snap.paused.reason === "preview" && !ui.holdPause) previewNow(true);
            return;
          }
          if (["done", "error", "stopped"].includes(snap.state)) {
            setRun({ active: false });
            if (snap.state === "done") c.toast.info({ text: `Done: ${snap.lora}` });
            draw();
            loadRuns();
            loadRecord(snap.run);                    // a failure offers Restore and continue again
            return;
          }
          refreshLive();
        }
        runPoll = setTimeout(tick, POLL);
      };
      runPoll = setTimeout(tick, POLL);
    }
    // The server is the truth. A window that sits idle on a pause (a tab left in the background, a missed poll) asks now and then and takes over what it finds.
    let syncPoll = 0;
    async function reconcile() {
      clearTimeout(syncPoll);
      if (!win) return;
      syncPoll = setTimeout(reconcile, POLL * 5);
      if (ui.run.active || ui.run.state !== "paused") return;
      let snap = null;
      try { snap = await api.trainRun(0); } catch { return; }
      if (!win || ui.run.active || ui.run.state !== "paused" || !snap || !snap.run) return;
      const moved = snap.state === "training" || (snap.state === "paused" && (snap.run !== ui.run.runId || snap.step !== ui.run.step));
      if (!moved) return;
      ui.before = "";
      if (snap.state === "training") {
        setRun({ shown: true, active: true, state: "training", runId: snap.run, set: snap.set || "", loss: snap.loss, times: snap.times || [], stepSeconds: snap.step_seconds, lastStep: snap.last_step_seconds, smooth: smooth(snap.loss), step: snap.step, total: snap.total, elapsed: snap.elapsed, message: snap.message, error: "", paused: null });
        draw();
        watch();
      } else {
        setRun({ shown: true, active: false, state: "paused", runId: snap.run, set: snap.set || "", loss: snap.loss, times: snap.times || [], stepSeconds: snap.step_seconds, lastStep: snap.last_step_seconds, smooth: smooth(snap.loss), step: snap.step, total: snap.total, elapsed: snap.elapsed, message: "", paused: snap.paused });
        draw();
        if (snap.paused && snap.paused.reason === "preview" && !ui.holdPause) previewNow(true);
      }
    }
    async function stop() {
      const made = ui.run.step || 0;
      if (made && !(await c.modal.dialogue({ title: "Stop this training", tone: "danger", confirmLabel: "Stop",
        message: `End it at step ${made} of ${ui.run.total || 0} for good? It cannot be carried on afterwards; Pause keeps it for later. LoRA files saved along the way stay.` }).result)) return;
      if (!runIsOpen(ui.run)) return;                  // it ended by itself while the question was open
      const waiting = ui.run.state === "paused" || ui.run.state === "previewing";
      setRun({ message: "Stopping" });
      refreshLive();
      if (ui.run.state === "previewing") { ui.stopAfterPreview = true; if (ui.previewRuns) { try { app.generate.cancel(); } catch { /* it was over */ } } }       // a preview that still waits for another run must not end that run
      try { await api.trainStop(); } catch (err) {
        ui.stopAfterPreview = false;
        setRun({ message: "" }); draw();
        c.toast.warn({ text: `The training was not stopped: ${err.message} Try again when the backend answers.` });
        return;
      }
      if (ui.run.state === "queued" || waiting) { setRun({ active: false, state: "stopped", message: "" }); draw(); }
    }
    /** The run the person paused, kept in this browser; `set` writes it ("" forgets). */
    function held(set) {
      try {
        if (set === undefined) return localStorage.getItem("fp.training.held") || "";
        if (set) localStorage.setItem("fp.training.held", set); else localStorage.removeItem("fp.training.held");
      } catch { /* private mode: known until the page closes */ }
      return "";
    }
    async function pause() {
      ui.holdPause = true;                            // a pause the person asked for stays: no preview step then carries on by itself
      held(ui.run.runId);                             // and the page opened again still knows it was theirs
      setRun({ message: ui.run.state === "previewing" ? "It will wait after this preview" : "Pausing at the end of this step" });
      refreshLive();
      if (ui.run.state === "training") { try { await api.trainPause(); } catch { /* the run goes on */ } }
      refreshLive();
    }
    /** A picture or clip made by the pipeline with the LoRA so far; when `auto`, training carries on afterwards. */
    const previewStrength = async () => { const v = Number(settingsOf(await setOf(ui.run.set)).preview_strength); return Number.isFinite(v) ? v : 1; };
    async function previewNow(auto) {
      const paused = ui.run.paused;
      if (!paused || !paused.preview || ui.run.state === "previewing") return;      // one preview at a time
      ui.stopAfterPreview = ui.previewRuns = false;
      const making = `Making a preview with the LoRA at step ${paused.step}`, waiting = "The preview waits until the run that is going is over";
      setRun({ state: "previewing", message: making });
      draw();
      let out;
      try {
        const strength = await previewStrength(), seed = parseInt(String(ui.run.runId).slice(0, 7), 16) || 1;          // one seed for all previews of a run: they differ by the training alone
        // The trainer reports its pause while the backend is still closing the training run, and a generation of the person's own may be going: a busy answer means wait and ask again, never skip this step's preview.
        for (let tries = 0; ; tries += 1) {
          out = app.runner && app.runner.preview ? await app.runner.preview({ lora: paused.preview, strength, seed, wanted: () => !ui.stopAfterPreview, onQueued: () => { ui.previewRuns = true; if (ui.run.message === waiting) { setRun({ message: making }); refreshLive(); } } }) : { error: "Previews need the app's Generate." };
          if (!out.busy || ui.stopAfterPreview || removed) break;
          if (tries === 3 && ui.run.message === making) { setRun({ message: waiting }); refreshLive(); }
          await new Promise((r) => setTimeout(r, BUSY_WAIT));
        }
      } catch (err) { out = { error: err.message }; }
      ui.previewRuns = false;
      if (removed) return;
      if (out.image) {
        const im = out.image;
        ui.previews.push({ id: `p${ui.previews.length + 1}`, step: paused.step, src: { kind: "output", type: im.type || "output", subfolder: im.subfolder || "", filename: im.filename }, media_kind: VIDEO.test(im.filename) ? "video" : "image" });
      } else if (!ui.stopAfterPreview) c.toast.warn({ text: out.error || "The preview could not be made." });
      if (ui.stopAfterPreview) { draw(); return; }
      setRun({ state: "paused", message: "" });
      if (auto && !ui.holdPause) launch(ui.run.runId); else draw();
    }
    // A run already going when the window opens (page reloaded): pick it up.
    async function resume() {
      if (ui.run.state === "previewing") return;            // its preview is being made here already
      try {
        const snap = await api.trainRun(0);
        if (snap.state === "paused") {
          ui.before = "";
          setRun({ shown: true, active: false, state: "paused", loss: snap.loss, times: snap.times || [], stepSeconds: snap.step_seconds, lastStep: snap.last_step_seconds, elapsed: snap.elapsed, smooth: smooth(snap.loss), step: snap.step, total: snap.total, message: "", runId: snap.run, set: snap.set || "", paused: snap.paused });
          ui.holdPause = !(snap.paused && snap.paused.reason === "preview") || held() === snap.run;      // a pause the person asked for waits for them; one for a preview step was never theirs, so the preview and the carrying on go ahead
          ui.tab = "train";
          if (!ui.holdPause) previewNow(true);
        } else if (snap.state === "training") {
          ui.before = "";
          setRun({ shown: true, active: true, state: "training", runId: snap.run, set: snap.set || "", loss: snap.loss, times: snap.times || [], stepSeconds: snap.step_seconds, lastStep: snap.last_step_seconds, smooth: smooth(snap.loss), step: snap.step, total: snap.total, elapsed: snap.elapsed, message: snap.message });
          ui.tab = "train";
          draw();
          watch();
        } else if (snap.state === "queued") {          // its set is still being sent, or the backend has not begun: Stop works from here too
          ui.before = "";
          setRun({ shown: true, active: true, state: "queued", runId: snap.run, loss: [], times: [], smooth: [], step: 0, total: snap.total, elapsed: 0, message: snap.message || "", error: "", paused: null });
          ui.tab = "train";
          draw();
          watch();
        }
      } catch { /* nothing to resume */ }
    }

    function open() {
      if (win) return;
      body = c.region.stack({ gap: "lg" });
      win = c.modal.generic({ title: "Make a LoRA", subtitle: "teach the model your style, in four steps", size: "xl", steady: "tall", closeOnOutside: false, body, origin: () => button.node,
        onClose: () => { win = null; session.flush(); clearTimeout(tagPoll); clearTimeout(syncPoll); } });
      syncPoll = setTimeout(reconcile, POLL * 5);
      offSession = session.on(draw);
      session.refresh().then(async () => {
        if (!session.name) {
          const remembered = (() => { try { return localStorage.getItem("fp.training.set") || ""; } catch { return ""; } })();
          const pick = session.sets.find((x) => x.name === remembered) || session.sets[0];
          if (pick) await session.open(pick.name);
        }
        draw();
        pollTaggers();                                // after the set is open: results that wait are put into the copy on screen
      });
      loadSources();
      resume();
      draw();
    }
    // A field that saves when it is left is left first; a caption still waiting for its save goes at once.
    const offLeave = app.dom.onWindow("pagehide", () => { app.dom.blur(); session.leave(); });
    const offAsk = app.dom.onWindow("beforeunload", (e) => { app.dom.blur(); if (session.leave()) e.preventDefault(); });
    const offOpen = session.on(() => { try { if (session.name) localStorage.setItem("fp.training.set", session.name); } catch { /* private mode */ } });

    return () => { removed = true; ui.run.active = false; clearTimeout(tagPoll); clearTimeout(runPoll); clearTimeout(syncPoll); timers.forEach(clearTimeout); if (offSession) offSession(); offOpen(); offLeave(); offAsk(); offBackend(); if (win) win.close(); };
  },
};
