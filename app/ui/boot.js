// Entry point: build the frame, start the core, load the features. Nothing here names a feature.
import { build } from "./shell/frame.js";
import { loadFeatures } from "./shell/features.js";
import { createSettings } from "./shell/settings.js";
import { createProject } from "./shell/project.js";
import { createPipelineState } from "./shell/pipeline_state.js";
import { createGenerate } from "./shell/generate.js";
import { createPipelineHistory } from "./shell/pipeline_history.js";
import { linkPipeline } from "./shell/pipeline_link.js";
import { api } from "./shell/api.js";
import { createSelection } from "./shell/selection.js";
import { createPlayhead } from "./shell/playhead.js";
import { createMaintenance, watchRestarts } from "./shell/maintenance.js";
import { syncSeparated } from "./shell/audio.js";
import { createKeys } from "./shell/keys.js";
import { createDom } from "./shell/dom.js";
import { steady } from "./shell/steady.js";
import { createPeek } from "./shell/peek.js";
import { createDock } from "./shell/dock.js";
import { hostFor } from "./shell/mounts.js";
import paths from "./modules.js";
import { composer as c } from "./composer/composer.js";
import { startLoading } from "./shell/loading.js";
import { install as lightPrivacy } from "./shell/envelope.js";

void lightPrivacy;

// Browser settings saved under the app's old name are carried over once.
try {
  for (const key of ["wheel", "welcomed", "timeline_peek", "models_all"]) {
    const old = localStorage.getItem(`funpack_${key}`);
    if (old !== null && localStorage.getItem(`funui_${key}`) === null) localStorage.setItem(`funui_${key}`, old);
  }
} catch { /* private window: nothing to carry over */ }

// First thing on screen, before the frame exists: the buttons arrive one by one and this says why.
const loading = startLoading(c);

// What the core offers a feature, by name. `on(fn)` hears every change; fn gets "open" when a
// different project was opened, "change" for an edit, "step" after the change that Undo or Redo made.
const heard = new Set();
const say = (what) => heard.forEach((fn) => { try { fn(what); } catch (err) { console.error(err); } });
const on = (fn) => { heard.add(fn); return () => heard.delete(fn); };
const windows = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("funui-project");          // the app's other windows in this browser
function notSaved(err, first) {
  console.warn(err);
  if (err.status === 404) c.toast.warn({ text: "This project was deleted in another window, so it is no longer saved here. Open another one, or make a new one." });
  else if (first) c.toast.warn({ text: `The project could not be saved: ${err.message} ${err.away ? "Keep this page open: your edits are saved when it is back." : "FunUI keeps trying."}` });
}
const project = createProject({ keepConsistent: syncSeparated, onSaved: (id) => windows && windows.postMessage(id), onChange: () => say("change"), onOpen: () => say("open"), onStep: () => say("step"), onJoined: () => link.adopt(), onError: notSaved, beforeSwitch: () => pipeline.settled() });
const catchUp = (id) => project.catchUp(id).then((moved) => moved && link.adopt()).catch(() => {});          // its pipeline too
if (windows) windows.onmessage = (e) => catchUp(e.data);
// A window of another browser or another machine cannot be heard: coming back to this one looks whether the project moved on.
window.addEventListener("focus", () => { if (project.project) catchUp(project.project.id); });
const pipeline = createPipelineState(api);
const generate = createGenerate({ pipeline });
const link = linkPipeline({ project, pipeline, onOpen: (fn) => on((what) => { if (what === "open") fn(); }), say: (text) => c.toast.warn({ text }) });
const pipelineHistory = createPipelineHistory({ pipeline, projectId: () => (project.project ? project.project.id : null) });
const frame = build(document.getElementById("app"));
const selection = createSelection({ project });
selection.on(() => say("select"));
const app = { editorSettings: [], toWindows: (id) => windows && windows.postMessage(id), timelineLanes: [], timelineView: {}, timelineSelection: { audio: null, overlay: null }, monitor: {}, mediaMenu: [], addMenu: [], mediaPeek: {}, sceneSections: [], clipTags: [], has: new Set(), actions: [], inputHooks: [], beforeRun: [], promptPrefix: [], lastRun: { typed: undefined, n: 0 }, runner: {}, project, pipeline, pipelineHistory, pipelineOwned: link.owns, pipelineWhy: link.why, generate, api, on, say, title: frame.setZoneTitle, selection, playhead: createPlayhead(), theme: window.ComposerTheme, dock: createDock(), maintenance: createMaintenance({ api, setupRunning: () => app.installs.setupRunning, flush: async () => { await project.flush(); if (project.unsaved) throw new Error("Your latest edits could not be saved, so nothing was changed. Try again in a moment."); } }), keys: createKeys(), dom: createDom(), peek: createPeek(), resetLayout: () => { frame.resetLayout(); app.dock.reset(); if (app.peek.auto && app.peek.auto.on()) app.peek.auto.toggle(); } };
// Which backend modules the server has (loaded, even if this model cannot use them). Unknown (server down) = assume all, so nothing is hidden by a failed fetch.
app.backendHold = { text: "" };
app.link = { phase: () => "connected" };       // how the backend is reached; the status feature says
app.installs = { state: null, key: "", prompted: false, setupRunning: false };       // the backend's install state and whether its restart prompt was shown
watchRestarts({ api, flush: async () => { await project.flush(); if (project.unsaved) throw new Error("unsaved"); },
  onBlock: (st) => { const text = (st && st.text) || ""; if (text !== app.backendHold.text) { app.backendHold.text = text; say("maintenance"); } },
  onFailed: (error) => c.toast.warn({ text: error }),
  onState: (m, restartNeeded) => {
    const state = { ...(m || {}), restart_needed: restartNeeded };
    const key = JSON.stringify(state);
    if (key !== app.installs.key) { app.installs.key = key; app.installs.state = state; say("installs"); }
    if (!restartNeeded) app.installs.prompted = false;
    else if (!app.installs.setupRunning && state.phase !== "installing" && !app.installs.prompted) {
      app.installs.prompted = true;
      app.maintenance.restart().catch((err) => c.toast.warn({ text: err.message }));
    }
  } });
const readModules = (ids) => (ids.length ? new Set(ids) : null);
let recheck = () => {};
let installed = await Promise.race([api.moduleNames(), new Promise((_, no) => setTimeout(() => no(new Error("slow")), 4000))])      // a stalled server must not leave the page blank
  .then(readModules).catch(() => null);
if (!installed) {            // until the server answers nothing is hidden by the failed fetch; once it does, what it does not have goes
  const again = setInterval(() => { api.moduleNames().then(readModules).then((got) => { if (got) {
    installed = got; clearInterval(again); recheck(); say("modules");
  } }).catch(() => {}); }, 3000);
}
app.hasModule = (id) => !installed || installed.has(id);
const settings = createSettings({ menubar: hostFor("menubar.menus") });
app.openSettings = (id) => settings.open(id);
const result = await loadFeatures(paths, { app, onProgress: loading.progress }).finally(loading.done);
recheck = result.recheck;
recheck();                    // the list may have come while the features were loading
settings.addButton();
app.maintenance.unread();
const openFirst = () => app.project.start((text) => c.notice.post({ id: "project-unread", tone: "warn", title: "A project could not be opened", text })).catch((err) => {
  const said = c.notice.post({ id: "no-project", tone: "warn", title: "No project is open", text: `Your projects could not be opened: ${err.message}`,
    action: c.button.sm({ label: "Try again", onClick: () => { said.remove(); openFirst(); } }) });
});
openFirst();
// A field that saves when it is left (a name, a number) is left first: what is typed in it is an edit too.
app.dom.onWindow("pagehide", () => { app.dom.blur(); project.leave(); });
// The last edit of a big project needs the page a moment longer: the browser asks before closing, and the save finishes meanwhile.
app.dom.onWindow("beforeunload", (e) => { app.dom.blur(); if (project.atRisk) { project.leave(); e.preventDefault(); } else if (app.runner.waiting && app.runner.waiting()) e.preventDefault(); });
app.dom.onPage("visibilitychange", () => { if (document.visibilityState === "hidden") project.leave(); });
steady();
// A file dropped outside a drop zone must not make the browser open it and leave the page (and the unsaved work in it).
for (const type of ["dragover", "drop"]) window.addEventListener(type, (e) => { if (e.dataTransfer && [...(e.dataTransfer.types || [])].includes("Files")) e.preventDefault(); });
window.FunUI = { frame, settings, app, ...result };
