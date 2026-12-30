// Generate / Selected / Stop: queue scenes one after another and put each result on Video 1, where its scene starts.
import { composer as c } from "../../composer/composer.js";
import { effFps, effFrames, sceneNo, firstScene } from "../../shell/scenes.js";
import { occupied } from "../../shell/clips.js";
import { pickedScenes as pickedOnes } from "../../shell/selection.js";
import { dropMedia } from "../../shell/edits.js";
import { keepRating, land, landingOf, pickTake, renderFor, takesOf } from "../../shell/takes.js";
import { QUEUED, RUNNING } from "../../shell/run.js";
import { jobsRunning, keyOf, onJobs, sameTake, stopJobs, untouched } from "../../shell/renders.js";
import { inPlace, noteLast } from "../../shell/place.js";
import { modelRate } from "../../shell/frame_grid.js";
import { buildInputs, rolesAt, textsBefore } from "./inputs.js";
import { offer } from "../../shell/actions.js";
import { keepsRecipe, typedOf } from "../recipe/words.js";
import { names } from "../../shell/bin.js";
import { showCompare } from "./compare.js";
import { brief } from "./brief.js";
import { plainly } from "../../shell/plainly.js";

const MAX_TAKES = 24;
const WAITING = "funui.generate-waiting";       // {pid, units (scene ids)}: the scenes of a Generate that this page has not started yet
// `commit`: a real run, so the shortcut revolver moves on to its next replacement
export const expand = (body) => fetch("/fun/api/prompt/expand", { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ ...body, commit: true, seed: Math.floor(Math.random() * 2 ** 31) || 1 }) }).then((r) => (r.ok ? r.json() : null));

export default {
  id: "generate",
  mount: "timeline.actions",
  needs: ["project", "pipeline", "generate", "api", "selection", "dom"],
  setup({ host, app }) {
    const p = app.project, g = app.generate;
    let said = false;
    const modName = (id) => { const m = app.pipeline.modulesById && app.pipeline.modulesById()[id]; return (m && m.title) || id; };          // the name the Settings page shows, not the internal id
    const tell = (text) => { if (!text) return; said = true; c.toast.warn({ text }); };       // no words, no toast: an empty one read as a message gone missing
    let failure = null;                                 // why the last run ended early: stays in the corner card until it is closed or the next run starts
    let failed = null;                                  // its title and words, to add what the failure cost
    const fail = (title, text) => { said = true; failed = [title, text]; failure = c.notice.post({ id: "generation-failed", tone: "danger", title, text, onClose: () => { failure = null; } }); };
    let late = null;                                    // the last run that was reported lost: its result still goes on the timeline if it comes after all
    let current = 0;                                    // the scene being queued: a refusal said meanwhile names it
    g.on("say", (t) => { const says = plainly(t); if (says && current) fail(`Scene ${current} was not started`, says); else tell(says); });          // a refusal stays until it is read
    const warned = new Set();                            // said once per Generate, not once per scene; it is no reason why nothing ran, so `said` stays as it is
    g.on("warn", (text) => { if (text && !warned.has(text)) { warned.add(text); c.toast.warn({ text }); } });
    g.on("hold", () => { held = true; draw(); }); g.on("release", () => { held = false; draw(); });   // while the page asks the backend whether a run is already going          // the pipeline check's refusals: said where the person is looking
    let busy = false, checking = false, stopped = false, held = false, lastStop = 0, tools = 0, toolKinds = [], toolWaits = "";          // tools: Upscale and Interpolate jobs the backend side still runs, also for a page that was reloaded meanwhile
    const blocked = () => (app.backendHold && app.backendHold.text) || "";       // the backend installs an add-on or restarts: nothing new starts

    // What a landing took from other scenes' videos in this run: { id (the scene it belonged to, or null), text }. Said once, when the run is over.
    let covered = [];
    /** Put a take on Video 1. One that is there already as it came (the same request again) stays as it is. */
    const drop = (pr, sc, take, here = true) => {
      if ((pr.video_clips || []).some((k) => k.scene_id === sc.id && sameTake(k, take) && Math.abs(k.start_sec - landingOf(pr, sc, take).start) < 0.01 && Math.abs(k.dur_sec - landingOf(pr, sc, take).dur) < 0.05)) return false;
      const { replaced } = land(pr, sc, take);
      covered = covered.filter((x) => x.id !== sc.id);          // made anew: what an earlier one took from it does not matter
      for (const { clip, sec } of replaced) {
        if (clip.scene_id === sc.id) continue;
        const no = clip.scene_id ? sceneNo(pr, clip.scene_id) : 0, whole = sec > clip.dur_sec - 0.05;
        covered.push({ id: clip.scene_id, here, text: `${here ? "" : `“${pr.name}”: `}The new video of Scene ${sceneNo(pr, sc.id)} replaced ${whole ? "all" : `${Math.max(0.1, sec).toFixed(1)} s`} of ${no ? `Scene ${no}'s video` : clip.media_ref ? `“${names.get(clip.media_ref) || "a video from the bin"}”` : "a video whose scene was removed"}.` });
      }
      return true;
    };
    const sayCovered = () => {
      if (covered.length) c.notice.post({ id: "video-covered", tone: "warn", title: "Part of another video was replaced", text: `${covered.map((x) => x.text).join(" ")}${covered.every((x) => x.here) ? " Undo brings it back, and the new video stays in the takes of its scene." : ""}` });
      covered = [];
    };
    /** `made`: how it was asked for, as it stood at the click: { frames, fps, rate, seed, text, expandedText }. -> false when the scene is gone. */
    const record = async (pid, sceneId, image, promptId, made = {}) => {
      app.lastRun.n += 1;
      const media = { filename: image.filename, subfolder: image.subfolder || "", type: image.type || "output" }, { seed, text, expandedText } = made;
      const here = Boolean(p.project) && p.project.id === pid;
      const takeIn = (pr) => {
        const sc = pr.scenes.find((s) => s.id === sceneId);
        if (!sc) return null;
        const frames = made.frames || effFrames(sc, pr), fps = made.fps || effFps(sc, pr), secs = frames / (made.rate || pr.frame_rate || 25);          // at the rate the model makes
        return { sc, take: { media, ...(promptId ? { promptId } : {}), ...(Number.isInteger(seed) ? { seed } : {}), rating: "", secs, frames, fps, ...(typeof text === "string" ? { text } : {}), ...(typeof expandedText === "string" ? { expandedText } : {}) } };       // the prompt that made it: what a rating of it is about
      };
      const free = (pr, { sc, take }) => { const { start, dur } = landingOf(pr, sc, take); return !occupied(pr, start, start + dur); };
      const add = (pr, copy) => {
        const it = takeIn(pr);
        if (!it) return false;
        const { sc, take } = it, takes = ((pr.scene_variants ||= {})[sc.id] ||= []), was = (pr.scene_renders || {})[sc.id];       // every render stays as a take: the one before keeps its rating
        if (was && was.media && takesOf(pr, sc).at < 0) takes.push({ media: was.media, ...(was.promptId ? { promptId: was.promptId } : {}), ...(Number.isInteger(was.seed) ? { seed: was.seed } : {}), rating: sc.rating || "", rated: sc.rated || {}, ...(was.durationSec ? { secs: was.durationSec } : {}), ...(was.frames ? { frames: was.frames } : {}), ...(was.expandedText !== undefined ? { expandedText: was.expandedText } : {}), ...(was.text !== undefined ? { text: was.text } : {}) });       // a render from before takes is a take too
        else keepRating(pr, sc);
        const again = takes.find((t) => sameTake(t, take));          // the same request as an earlier take: the backend gave that take's video, so it is not a new one
        if (again) { if (!copy) tell(`Nothing new was made: the seed and all settings are the same as for Take ${takesOf(pr, sc).list.indexOf(again) + 1}, so that take is on the timeline.`); }
        else takes.push(take);
        while (takes.length > MAX_TAKES) { const at = takes.findIndex((t) => !t.rating); takes.splice(at < 0 || at === takes.length - 1 ? 0 : at, 1); }       // the oldest unrated goes first; a rated take stays as long as anything else can go
        (pr.scene_renders ||= {})[sc.id] = renderFor(take);
        Object.assign(sc, again ? { rating: again.rating || "", rated: again.rated || {} } : { rating: "", rated: {} });       // a new render has not been rated yet
        // Where nothing is in the way it lands with the take, also in the versions Undo goes back to. What it would replace is replaced in a step of its own, so Undo brings that back.
        if (!here || free(pr, it)) { if (copy) land(pr, sc, take); else drop(pr, sc, take, here); }
        return true;
      };
      try {
        if (!(await p.addMadeTo(pid, add))) return false;
        const open = p.project && p.project.id === pid && here ? takeIn(p.project) : null;
        if (open && !free(p.project, open)) p.edit((pr) => { const it = takeIn(pr); return drop(pr, it.sc, it.take); });
        return true;
      } catch { tell("The result could not be saved to its project."); return undefined; }
    };

    const unwiredText = (unwired, left) => `${unwired} reference(s) did not fit this pipeline and are not used: ${(left || []).map((l) => `${names.get(l.id) || l.id} (looked for ${l.what ? `${l.what}, ${l.at.replace("assets.", "")}` : l.at.replace("assets.", "")}: ${l.why})`).join("; ")}.`;
    // `times` > 1: the same shots again, only the seed differing (the prompt's random picks are drawn once), so the takes can be compared.
    // `once`: for a single run only - seedOf(unit) says the seed for every seed input; onQueued runs once the backend has taken (or refused) the run.
    // This page's own upscale, or one the server still runs for a reloaded page or another tab.
    const upscaling = async () => {
      if (app.has && app.has.has("upscale.model")) return true;
      let timer;
      try { return Boolean(await Promise.race([Promise.resolve(app.api.upscaleBusy ? app.api.upscaleBusy() : null).then((r) => r && r.busy), new Promise((r) => { timer = setTimeout(() => r(false), 5000); })])); }
      catch { return false; }       // a server that does not answer, or errs, is not "busy"
      finally { clearTimeout(timer); }
    };
    /** What has to be asked before a run can start. -> whether it may; says why not. */
    async function mayRun() {
      if (blocked()) { tell(blocked()); return false; }
      if (app.api.backend) {
        try {
          const backend = await app.api.backend();
          if (backend && backend.phase === "reconnecting") { tell("The connection to the backend is being restored. Generate again when it is back."); return false; }
          if (backend && backend.phase === "none") {
            c.notice.post({ id: "connect-backend", tone: "warn", title: "Connect a backend", text: "A backend is needed to generate video. Connect one in Settings.", action: c.button.sm({ label: "Open backend settings", onClick: () => app.openSettings?.("remote") }) }).open(true);
            return false;
          }
        } catch { /* the normal queue error explains a connection that cannot be checked */ }
      }
      if (p.gone) { tell("This project was deleted in another window, so a result would have no place to go. Open another one, or make a new one."); return false; }
      if (busy) { tell("A run is already going: wait for it, or Stop it."); return false; }
      if (await upscaling()) { tell("An upscale model is running. It shares the backend's model memory, so Generate when it has finished."); return false; }
      if (busy) { tell("A run is already going: wait for it, or Stop it."); return false; }       // one that was started while the server was asked
      return true;
    }
    // The scenes that still wait for their turn live in this page only: the page asks before it closes, and says it when it was closed all the same.
    let waiting = 0;
    const waits = (pid, units) => {
      waiting = units.length;
      try { if (units.length) sessionStorage.setItem(WAITING, JSON.stringify({ pid, units: [...new Set(units)] })); else sessionStorage.removeItem(WAITING); } catch { /* private mode: only the question before closing */ }
    };
    app.runner.waiting = () => waiting;
    // A run belongs to the project of its click. While another one is open, the scenes that wait do not start: said at once, with the way back.
    let runOf = null, aside = null;                     // {id, name}; its entry in the corner card
    app.runner.elsewhere = () => (runOf && p.project && p.project.id !== runOf.id ? runOf.name : "");
    app.runner.holds = (id) => Boolean(runOf && runOf.id === id);
    app.runner.stop = () => { stopped = true; g.cancel(); };
    const putAside = () => { const old = aside; aside = null; if (old) old.remove(); };
    const sayAside = () => {
      if (!app.runner.elsewhere() || !waiting || stopped) { putAside(); return; }
      if (aside) return;
      const { id, name } = runOf;
      aside = c.notice.post({ id: "run-aside", tone: "warn", title: `“${name}” is still generating`, text: `${waiting === 1 ? "1 scene waits" : `${waiting} scenes wait`} for the one being made. ${waiting === 1 ? "It starts" : "They start"} only if “${name}” is open again by then.`,
        action: c.button.sm({ label: "Open it again", onClick: () => p.open(id) }) });
      aside.open(true);
    };
    let turn = null;                                    // {scene, left}: the scene a run of several is at
    app.runner.turn = () => turn;
    // Scenes of a Generate that never had their turn: said until it is closed or they are made, with the button that makes exactly these.
    let owed = null;                                    // {units, note}
    const notStarted = (pid, units, why, name = "") => {
      if (owed) owed.note.remove();
      const n = units.length;
      const note = c.notice.post({ id: "run-owed", tone: "warn", title: `${name ? `“${name}”: ` : ""}${n === 1 ? "1 scene was" : `${n} scenes were`} not started`, text: why,
        action: c.button.sm({ label: n === 1 ? "Generate it" : "Generate them", title: "Makes only the scenes that were not started", onClick: async () => {
          if (!p.project || p.project.id !== pid) { try { await p.open(pid); } catch (err) { tell(`The project could not be opened: ${err.message}`); return; } }
          if (p.project && p.project.id === pid) runUnits(p.scenes.map((s) => s.id).filter((id) => units.includes(id)));
        } }), onClose: () => { owed = null; } });
      owed = { units, note };
      note.open(true);
    };
    const lostTurns = () => {
      let was = null;
      try { was = JSON.parse(sessionStorage.getItem(WAITING) || "null"); sessionStorage.removeItem(WAITING); } catch { /* as above */ }
      if (was && Array.isArray(was.units) && was.units.length) notStarted(was.pid, was.units, "The page was closed or loaded again during Generate.");
    };
    async function runUnits(units, times = 1, once = {}) {
      if (checking) return;                       // the click before this one is still being looked at
      const pid = p.project && p.project.id;       // the project of the click: another one opened during the checks does not start in its place
      checking = true; stopped = false; draw();
      let may = false;
      try { may = await mayRun() && !stopped; } finally { checking = false; if (!may) draw(); }
      if (!may) return;
      if (!p.project || p.project.id !== pid) { tell("Not started: another project was opened."); draw(); return; }
      busy = true; draw();
      const one = firstScene(p.project);          // a run that starts with nothing picked picks Scene 1
      if (one && app.selection && !app.selection.ids.length && !(app.selection.clips || []).length) app.selection.pick(one.id);
      if (owed && owed.units.every((u) => units.includes(u))) owed.note.remove();
      runOf = { id: pid, name: p.project.name || "Untitled" };
      let made = 0, moved = false, undone = [];
      said = false; warned.clear(); covered = [];
      if (failure) failure.remove();
      failed = null;
      try {
        app.dom.blur();           // a field still being typed in commits first, however Generate was started
        await Promise.all((app.beforeRun || []).map((f) => f().catch(() => {})));      // an edit still on its way (the Story box) lands first
        // A project's pipeline still going in is the one this run uses, not the last one's.
        // a typed value is already live and is never waited on; only a pipeline still going in, or a node change, is
        const ready = app.pipeline.readyToRun || app.pipeline.settled;
        if (ready && !(await ready())) { tell("Not started: this project's pipeline, or a change to it, is still on its way. The backend is slow to answer; try again in a moment."); return; }
        if (app.pipelineOwned && !app.pipelineOwned()) { tell(`Not started: ${(app.pipelineWhy && app.pipelineWhy()) || "this project's pipeline is not loaded yet."}`); return; }
        // The pipeline as it is NOW, at the click: every shot of this run uses it, whatever is opened or edited meanwhile.
        const frozen = (once.slots || ((s) => s))(structuredClone(app.pipeline.slots() || []));
        if (times > 1 && !rolesAt(frozen, "generation.seed").length) { tell("This pipeline has no seed input the app controls, so the takes would all come out the same."); return; }
        // The project too: text, lengths and references edited after the click reach the next Generate, not this one's later shots.
        const snap = structuredClone(p.project);
        // A picture deleted from the bin (in another project, or on another machine) is still named by id here: it would fail the run in the backend.
        const bin = await Promise.resolve().then(() => app.api.media()).then((r) => new Set((r.media || []).map((m) => m.id)), () => null);
        const dead = (id) => Boolean(bin) && !bin.has(id);
        const prune = (pr) => dropMedia(pr, dead);
        if (prune(snap)) { tell("Some pictures this project used are no longer in the media bin; they were removed from their scenes."); p.addMade(prune); }
        const fixedSeed = times === 1 && p.pref("random_seed", true) === false;        // takes are compared across seeds: always fresh ones
        const drawn = new Map();
        const same = times > 1 ? (body) => { const key = JSON.stringify(body); if (!drawn.has(key)) drawn.set(key, expand(body)); return drawn.get(key); } : expand;
        let ended = false;                                  // by Stop, here or in another window
        let told = false;                                   // the wait is said once per Generate
        const waitForUpscale = async () => {       // an Always upscale of the shot before may be running: the next shot waits for it
          while (!stopped && await upscaling()) {
            if (!told) { told = true; tell("Waiting for the upscale model to finish before the next shot."); }
            await new Promise((r) => setTimeout(r, 2000));
          }
        };
        const queue = Array.from({ length: times }, () => units).flat();
        for (const [i, unit] of queue.entries()) {
          if (stopped) break;
          waits(pid, queue.slice(i + 1)); undone = queue.slice(i);
          turn = queue.length > 1 ? { scene: sceneNo(snap, unit), left: queue.length - i - 1 } : null;
          await waitForUpscale();
          if (stopped) break;
          if (!p.project || p.project.id !== pid) { moved = true; waiting += 1; break; }
          const root = snap.scenes.find((s) => s.id === unit);
          if (!root || !p.project.scenes.some((s) => s.id === root.id)) continue;               // deleted since the click
          if (root.excluded) continue;
          const frames = effFrames(root, snap);
          const { inputs, expandedText, unwired, left, noPrompt, notes, placed } = await buildInputs({ project: snap, scene: root, slots: frozen, expand: same, frames, hooks: app.inputHooks, ...(once.wordsOf ? { words: once.wordsOf(unit, root) } : {}), ...(once.seedOf ? { seed: () => once.seedOf(unit) } : fixedSeed ? { seed: null } : {}), prefix: textsBefore(app, root, snap) });
          app.lastRun.typed = (root.text || "").trim();        // what a Chat comment made now would be about
          const seeded = rolesAt(frozen, "generation.seed")[0];
          const seed = seeded ? (inputs[seeded.slot.id] || {})[seeded.role.input] ?? (seeded.slot.inputs || {})[seeded.role.input] : undefined;
          if (seeded) app.lastRun.seed = seed;      // shown in ⏱ Sampler, to keep a liked one
          if (stopped) break;
          if (noPrompt && !made) tell("This pipeline has no prompt input, so the scene text is not sent.");
          notes.forEach(tell);
          for (const x of placed || []) app.api.carryLog(pid, { scene_id: root.id, ...x }).catch(() => {});        // the Log records where a carried picture went; no toast
          if (unwired) tell(unwiredText(unwired, left));
          await waitForUpscale();       // asked again right before queueing: the shot's inputs took time to build
          if (stopped) break;
          if (!p.project || p.project.id !== pid) { moved = true; waiting += 1; break; }          // the wait can take minutes
          // The page's own guard does not see another tab: the backend's queue does. Asked per shot: between this run's shots it is empty.
          if (app.api.projectQueued && (await app.api.projectQueued(pid))) { tell("This project already has a run in the backend's queue (another tab or window?). Wait for it, or Stop it there."); break; }
          if (!p.project || p.project.id !== pid) { moved = true; waiting += 1; break; }          // the queue answer can take seconds
          const asked = { frames, fps: effFps(root, snap), seed, rate: modelRate(frozen) || undefined, text: root.text || "", expandedText,
            typed: typedOf({ project: snap, scene: root, slots: frozen, sent: expandedText, before: textsBefore(app, root, snap) }), ...(keepsRecipe(snap) ? {} : { recipe: false }) };          // travels with the run: a page loaded again puts the result where it belongs
          const done = g.waitForTerminal();             // listening before the run starts, so a fast one is not missed
          said = false;
          current = sceneNo(snap, root.id);
          const queued = await g.generate({ sceneId: root.id, projectId: pid, inputs, slots: frozen, made: asked });
          current = 0;
          if (!queued) {
            done.cancel();
            const n = sceneNo(snap, root.id);          // which clip: in a run of several, the toast alone does not say
            if (!said) fail(`Scene ${n} was not started`, (g.run.state.error && g.run.state.error.message) || "The run could not be queued. Is a backend connected, and is a run already going?");
            break;
          }
          if (stopped) g.cancel();                      // Stop landed while this one was being queued
          if (!made && (!app.hasModule || app.hasModule("taste") || app.hasModule("attention_steering"))) app.api.newTasteGeneration(g.run.state.promptId).catch(() => {});        // a run really started: the last run's unrated clips can no longer be paired with what it learned
          made += 1;
          const end = await done;
          if (end === g.CANCELLED) { ended = true; break; }
          const images = g.run.state.images;
          if (end !== g.DONE) {                         // the backend's own words: which module, and why
            const e = g.run.state.error;
            late = { promptId: g.run.state.promptId, keep: (image, id) => record(pid, unit, image, id, asked) };
            fail(`Scene ${sceneNo(snap, root.id)}: generation failed${e && e.module ? ` in ${modName(e.module)}` : ""}`, brief((e && e.message) || "The log has the backend's message."));
            if (e && e.held) tell(`${modName(e.module)} sits out from now on. Turn it back on in Settings > Models & Pipeline.`);
            if (images.length && await record(pid, unit, images[images.length - 1], g.run.state.promptId, asked)) tell("The part of the video finished before the failure is on the scene.");
            break;
          }
          if (!images.length) { tell("The backend finished without a result. Try again."); break; }
          const kept = await record(pid, unit, images[images.length - 1], g.run.state.promptId, asked);       // the next shot may continue from this one: it must be there first
          if (kept === false) tell(`Scene ${sceneNo(snap, root.id)} was removed while it was being made, so its result is not on the timeline. Undo brings the scene back with it. Its file is under Generated in Settings ▸ Generated & Output Files until FunUI starts again.`);
          for (const key of ["scene_renders", "video_clips"]) snap[key] = structuredClone(p.project[key] || (key === "video_clips" ? [] : {}));                       // ...and in what the next shot reads
        }
        if (waiting && !stopped && !ended) {                // the loop was left early: the scenes after it are not made, and that is said
          const rest = waiting === 1 ? "The 1 scene after it was not started." : `The ${waiting} scenes after it were not started.`;
          if (failed) fail(failed[0], `${failed[1]} ${rest}`);
          else if (moved) {                                 // stays until it is read: the person is busy in the other project
            said = true;
            putAside();
            notStarted(pid, [...new Set(undone)], "Another project was open when their turn came.", runOf.name);
          } else tell(rest);
        }
        if (!made && !stopped && !said) tell(p.project && p.project.scenes.length ? "Nothing to generate: every scene is left out." : "Nothing to generate yet: add a scene with “＋ Add” above the timeline and write its prompt.");
      } finally { sayCovered(); waits(pid, []); turn = null; runOf = null; putAside(); busy = false; draw(); }
    }
    app.runner.units = (units, times) => runUnits(units, times);
    /** Quick A/B: the picked scene(s) once more with every enhancement off (the speed settings stay) and the seed each one's current take was made with, so the two videos differ only by the enhancements. Nothing stays changed. */
    app.runner.quickAB = async () => {
      if (busy) { tell("A run is already going: wait for it, or Stop it."); return; }
      if (!p.project) return;
      const renderOf = (u) => { const r = (p.project.scene_renders || {})[u]; return r && r.media ? { media: r.media, render: r, seed: r.seed, scene: u } : null; };
      const picked = unitsOf(pickedScenes()), before = new Map(picked.map((u) => [u, renderOf(u)])), laid = structuredClone(p.project.video_clips || []);
      const units = picked.filter((u) => Number.isInteger((before.get(u) || {}).seed));
      if (!units.length) { tell("Quick A/B needs a video to compare with, and the seed it was made with: generate the scene once first."); return; }
      const pid = p.project.id;
      // The finished prompt of the clip too, while its text is unchanged: expanding it again may draw other variants, and then not only the enhancements differ.
      const wordsOf = (u, root) => { const r = before.get(u).render; return typeof r.expandedText === "string" && r.text === (root.text || "") ? r.expandedText : undefined; };
      await runUnits(units, 1, { seedOf: (u) => before.get(u).seed, wordsOf, slots: app.pipeline.plainRun });          // off in this run's own copy: the switches on the screen stay as they are
      if (!p.project || p.project.id !== pid) return;
      const pairs = units.map((u) => [before.get(u), renderOf(u)]).filter(([b, a]) => b && a && keyOf(b.media) !== keyOf(a.media));
      const remade = (x, y) => (x.text !== undefined && x.text !== y.text) || (Boolean(x.durationSec && y.durationSec) && Math.abs(x.durationSec - y.durationSec) > 0.05);
      const after = JSON.stringify(p.project.video_clips || []);
      const back = (some) => p.edit((pr) => {
        const whole = some.length === units.length && JSON.stringify(pr.video_clips || []) === after;          // the timeline is as the run left it: it comes back with its cuts
        some.forEach(({ was: b }) => {
          const sc = pr.scenes.find((s) => s.id === b.scene), at = sc ? takesOf(pr, sc).list.findIndex((t) => sameTake(t, b.render)) : -1;
          if (at >= 0) pickTake(pr, sc, at);
        });
        if (whole) pr.video_clips = structuredClone(laid);
        return true;
      });
      // The clip as the model made it, where it is still among the takes: an upscale or interpolation afterwards is not what is compared.
      const rawOf = (b) => { if (untouched(b.media)) return b.media; const t = ((p.project.scene_variants || {})[b.scene] || []).find((x) => x.media && b.render.promptId && x.promptId === b.render.promptId && untouched(x.media)); return t ? t.media : b.media; };
      if (pairs.length) showCompare({ pairs: pairs.map(([b, a]) => ({ was: b, scene: sceneNo(p.project, b.scene), before: rawOf(b), worked: !untouched(rawOf(b)), swapped: rawOf(b) !== b.media, after: a.media, seed: b.seed, changed: remade(b.render, a.render) })), back });
      else if (g.run.state.phase === g.DONE) tell("Quick A/B: with the enhancements off the model made the very same video, so there is nothing to compare.");
    };
    /** One run for the Training window: the pipeline as it is, the LoRA module set to try only `lora`, the picked scene (else the first one) and the project's own settings.
     *  Nothing is put on the timeline; resolves to {image} or {error}. */
    /** One run with the LoRA being trained and nothing else in the LoRA module. `wanted()`: asked again right before the run is queued; `onQueued`: from then on Stop ends this run. */
    app.runner.preview = async ({ lora, strength = 1, seed, wanted = () => true, onQueued = () => {} }) => {
      if (await upscaling()) return { busy: true, error: "An upscale model is running. It shares the backend's model memory, so the preview waits for it." };
      if (busy || held || g.state().phase === QUEUED || g.state().phase === RUNNING) return { busy: true, error: "A run is already going: the preview waits for it." };       // after the wait: a Generate may have started meanwhile
      if (!p.project) return { error: "Open a project first: the preview uses its settings." };
      const frozen = app.pipeline.keepOn ? app.pipeline.keepOn(structuredClone(app.pipeline.slots() || []), "lora") : structuredClone(app.pipeline.slots() || []);       // also while the module, or every enhancement, is off: a preview without the LoRA shows nothing
      const slot = frozen.find((s) => s.module === "lora");
      if (!slot) return { error: "The LoRA module is not in this pipeline, so there is nowhere to try the LoRA. Turn it on in Settings ▸ Models & Pipeline." };
      slot.bypassed = false;
      slot.inputs = { ...slot.inputs, count: 1, file_1: lora, strength_1: strength, text_strength_1: 1, stage_1: "Both" };      // only this LoRA, whatever else is set
      const snap = structuredClone(p.project);
      const first = [p.selected, ...p.scenes].find((s) => s && !s.excluded), root = first && snap.scenes.find((s) => s.id === first.id);
      if (!root) return { error: "The project has no scene to make, so there is nothing to preview with." };
      const frames = effFrames(root, snap);
      busy = true; draw();
      try {
        await Promise.all((app.beforeRun || []).map((f) => f().catch(() => {})));
        const { inputs, unwired, left } = await buildInputs({ project: snap, scene: root, slots: frozen, expand, frames, hooks: app.inputHooks, ...(Number.isInteger(seed) ? { seed: () => seed } : {}), prefix: textsBefore(app, root, snap) });
        if (unwired) tell(unwiredText(unwired, left));
        if (await upscaling()) return { busy: true, error: "An upscale model is running. It shares the backend's model memory, so the preview waits for it." };
        if (!wanted()) return { error: "The preview was stopped." };
        const done = g.waitForTerminal();
        const queued = await g.generate({ sceneId: root.id, projectId: snap.id, inputs, slots: frozen, made: { preview: true } });
        if (!queued) { done.cancel(); return { error: (g.run.state.error && g.run.state.error.message) || "The preview could not be queued. Is a backend connected?" }; }
        if (wanted()) onQueued(); else g.cancel();
        const end = await done;
        const images = g.run.state.images;
        if (end === g.DONE && images.length) return { image: images[images.length - 1] };
        const e = g.run.state.error;
        return { error: end === g.CANCELLED ? "The preview was stopped." : e && e.message ? `The preview failed${e.module ? ` in ${modName(e.module)}` : ""}: ${e.message}` : "The preview finished without a result." };
      } finally { busy = false; draw(); }
    };
    const pickedScenes = () => { const hit = p.project ? pickedOnes(app) : []; return hit.length ? hit : [p.project && !(app.selection.clips || []).length && firstScene(p.project)].filter(Boolean); };       // every picked scene, also by one of its videos; with nothing picked, Scene 1
    /** The ids of these scenes in the order of the plan: a scene can go on from the one before it only when that one is made first. */
    const unitsOf = (scenes) => { const ids = new Set(scenes.map((s) => s.id)); return p.scenes.map((s) => s.id).filter((id) => ids.has(id)); };

    const put = inPlace(host);
    let drawn = "";
    // While the install card shows the details nothing is written beside the buttons (the tooltip keeps the sentence); a backend that never came back still says so.
    const cardShows = () => Boolean(app.installs && app.installs.state && app.installs.state.phase === "installing");
    function draw() {
      const open = p.project;
      const picked = open ? pickedScenes().length : 0, key = `${busy}|${checking}|${held}|${blocked()}|${g.state().phase}|${Boolean(open)}|${picked}|${jobsRunning()}|${tools}|${toolKinds.join(",")}|${toolWaits}`;
      if (key === drawn) return;          // progress ticks must not rebuild the buttons
      drawn = key;
      const why = blocked();
      const working = busy || checking || held || jobsRunning() > 0 || tools > 0 || g.state().phase === QUEUED || g.state().phase === RUNNING;     // also a run this page did not start; an Upscale or Interpolate holds the card too, so Generate stays on "Generating…" until it ends or is stopped
      const activity = checking ? "Checking…" : g.state().phase === QUEUED ? "Queued…" : g.state().phase === RUNNING || busy || held ? "Generating…" : (jobsRunning() || tools) && toolWaits ? "Waiting…" : jobsRunning() || tools ? toolKinds.length === 1 && toolKinds[0] === "upscale" ? "Upscaling…" : toolKinds.length === 1 && toolKinds[0] === "interpolate" ? "Interpolating…" : "Processing…" : "Generate";
      const go = c.button.sm({ icon: "play", label: activity, minChars: 16, tone: "primary", busy: working, disabled: working || Boolean(why) || !open, title: why || (activity === "Waiting…" ? toolWaits : "") || "Generate every scene of the Scenes row, except left-out ones. Each video lands on Video 1 where its scene starts and replaces what is there; the earlier one stays as a take of the scene. Right-click for Generate selected.",
        onClick: () => runUnits(unitsOf(p.scenes)) });
      go.node.id = "funui-generate";
      go.node.addEventListener("contextmenu", (event) => {
        event.preventDefault();
        c.menu.dropdown({ anchor: go, items: [{ id: "selected", label: picked > 1 ? `Generate selected (${picked})` : "Generate selected", disabled: working || Boolean(why) || !picked }], onPick: (id) => { if (id === "selected") runUnits(unitsOf(pickedScenes())); } });
      });
      const stop = c.button.sm({ label: "■ Stop", tone: "danger", disabled: !working, title: !working ? "Nothing is running" : "Stop the run that is going, and any Upscale or Interpolate in progress. A streamed run ends now and keeps what is finished; double click to discard it instead.", onClick: () => {
        if (checking) { stopped = true; return; }          // not started yet: it does not start
        stopJobs();
        if (app.api.stopToolJobs) app.api.stopToolJobs().catch(() => {});
        const now = Date.now(), twice = now - lastStop < 500;
        lastStop = now;
        if (working) {
          stopped = true;
          putAside();
          Promise.resolve(g.cancel(twice)).then((sent) => { if (sent === false && [QUEUED, RUNNING].includes(g.state().phase)) tell("Stop did not reach the backend, so the run goes on. Press Stop again."); });
        }
      } });
      put(go.node, stop.node, ...(why && !cardShows() ? [noteLast(c.text.sm({ text: why }).node)] : []));
    }
    // A run found after a reload belongs to this page's last session: its result still goes on the timeline.
    const claim = ({ sceneId, projectId, made = {} }) => {
      if (!(p.project && p.project.id === projectId && p.scenes.some((s) => s.id === sceneId))) return false;
      const finish = (end) => {
        const im = g.run.state.images;
        if ((end === g.DONE || end === g.FAILED) && im.length) record(projectId, sceneId, im[im.length - 1], g.run.state.promptId, { ...made, rate: made.rate || modelRate(app.pipeline.slots()) }).then(sayCovered);
        if (end === g.DONE && im.length) { /* on the timeline */ }
        else if (end === g.FAILED) tell((g.run.state.error && g.run.state.error.message) || "A run from before the reload failed.");
        else if (end !== g.CANCELLED) tell("A run from before the reload ended without a result that could be attached. Generate again.");
        busy = false; draw();
      };
      const now = g.run.state.phase;                 // a run that ended while the page reloaded is over already: nothing to wait for
      if (now === g.DONE || now === g.FAILED || now === g.CANCELLED) { finish(now); return true; }
      busy = true; draw();                           // Stop works on it, Generate waits
      g.waitForTerminal().then(finish);
      return true;
    };
    // The page may know the run before it has opened a project, and another project may be the open one: the result goes to its own project all the same.
    g.on("adopt", (a) => {
      if (a.made && a.made.preview) {                 // a training preview goes on no clip: the training window makes this step's preview again
        const over = () => { busy = false; draw(); };
        if ([g.DONE, g.FAILED, g.CANCELLED].includes(g.run.state.phase)) return;
        busy = true; draw();
        g.waitForTerminal().then(over);
        return;
      }
      if (claim(a)) return;
      let offs = [];
      const look = () => {                            // until its project opens, or the run is over
        if (!p.project || !offs.length) return;
        const over = () => { offs.forEach((f) => f()); offs = []; };
        const { phase, images, promptId, error } = g.run.state;
        if (p.project.id === a.projectId) { over(); if (!claim(a)) tell("A run from before the reload is on, but its scene was removed. Its result will be under Generated in Settings ▸ Generated & Output Files until FunUI starts again."); return; }
        if ((phase === g.DONE || phase === g.FAILED) && images.length) {
          over();
          if (phase === g.FAILED) tell((error && error.message) || "A run from before the reload failed.");
          Promise.resolve(record(a.projectId, a.sceneId, images[images.length - 1], promptId, a.made || {})).then((kept) => {
            sayCovered();
            if (kept === true) c.toast.info({ text: phase === g.DONE ? "A run from before the reload finished. Its result is in its own project." : "The part of the video finished before the failure is in its own project." });
            else if (kept === false) tell("A run from before the reload finished, but its scene was removed. Its file is under Generated in Settings ▸ Generated & Output Files until FunUI starts again.");
          });
        } else if (phase === g.DONE || phase === g.FAILED) { over(); tell((error && error.message) || "A run from before the reload ended without a result."); }
        else if (phase === g.CANCELLED) over();
      };
      offs = [app.on(look), g.subscribe(look)];
      look();
    });
    draw();
    lostTurns();
    const askTools = () => { Promise.resolve().then(() => app.api.toolJobs && app.api.toolJobs()).then((r) => { const n = r && Array.isArray(r.running) ? r.running.length : 0; const kinds = r && Array.isArray(r.kinds) ? r.kinds : [], waits = (r && r.waiting) || ""; if (waits !== toolWaits) { toolWaits = waits; draw(); } if (n !== tools || kinds.join() !== toolKinds.join()) { tools = n; toolKinds = kinds; draw(); } }).catch(() => {}); };
    askTools();
    const toolTimer = setInterval(askTools, 3000);
    if (toolTimer && toolTimer.unref) toolTimer.unref();
    // A run the connected backend did not know is found again once the backend that has it is connected.
    const recover = (state) => {
      if (!late || state.phase !== g.DONE || state.promptId !== late.promptId || !state.images.length) return;
      const { keep, promptId } = late;
      late = null;
      Promise.resolve(keep(state.images[state.images.length - 1], promptId)).then((kept) => {
        sayCovered();
        if (kept === true) c.toast.info({ text: "The run came back with its result: it is on its scene now." });
        else if (kept === false) tell("The run came back with its result, but its scene was removed meanwhile. Its file is under Generated in Settings ▸ Generated & Output Files until FunUI starts again.");
      });
    };
    const offRun = g.subscribe((state) => { recover(state); draw(); }), offJobs = onJobs(draw);          // the Stop button also shows while an Upscale or Interpolate runs
    const offApp = app.on((what) => { sayAside(); if (what === "generate.scene" && p.selected) runUnits(unitsOf([p.selected]));
      else if (what === "generate.selected" && pickedScenes().length) runUnits(unitsOf(pickedScenes())); else draw(); });
    const offers = [offer(app, { id: "generate-all", hint: "Makes every scene of the Scenes row.", label: "Generate", icon: "play", run: () => { if (p.project) runUnits(unitsOf(p.scenes)); } }),
      offer(app, { id: "generate-selected", hint: "Makes only the picked scenes.", label: "Generate selected", icon: "playOne", run: () => { if (pickedScenes().length) runUnits(unitsOf(pickedScenes())); } })];
    return () => { clearInterval(toolTimer); offRun(); offJobs(); offApp(); offers.forEach((f) => f()); };
  },
};
