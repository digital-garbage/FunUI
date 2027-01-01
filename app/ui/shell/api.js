// The server's routes, one line each. An error carries the sentence the server gave, not a bare status.
import { clientId } from "./client.js";

const BASE = "/fun";
export const AWAY = "FunUI does not answer. It may be closed or starting again.";

/** fetch, with words of ours when nobody answers (the browser's own are "Failed to fetch"). `away`: it was never answered. */
export const reach = (input, init) => fetch(input, init).catch((err) => {
  if (["AbortError", "TimeoutError"].includes(err && err.name)) throw err;
  throw Object.assign(new Error(AWAY), { away: true, cause: err });
});
const TRAIN = "/api/m/training_lora";

function why(res, payload) {
  const p = payload && typeof payload === "object" ? payload : {};
  const detail = Array.isArray(p.detail) ? p.detail.map((d) => (d && d.msg) || JSON.stringify(d)).join("; ") : p.detail;
  const list = (p.problems && p.problems.length ? p.problems : p.refused) || [];
  return [detail, p.why, p.error, list.join("; ")].find((s) => typeof s === "string" && s.trim()) || `HTTP ${res.status}`;
}

/** POST and read server-sent events ("data: {json}" blocks) as they arrive; resolves the {kind: "result"} event's result. */
export async function streamEvents(path, body, onEvent) {
  const res = await reach(BASE + path, body === undefined ? { method: "GET" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (body === undefined && res.ok && /json/.test(res.headers.get("content-type") || "")) return null;          // nothing to follow
  if (!res.ok || !res.body) {
    const payload = await res.json().catch(() => null);
    throw Object.assign(new Error(why(res, payload)), { status: res.status });
  }
  const reader = res.body.getReader(), decoder = new TextDecoder();
  let buf = "", result = null;
  const take = (block) => {
    const line = block.split("\n").find((l) => l.startsWith("data:"));
    if (!line) return;
    let ev; try { ev = JSON.parse(line.slice(5)); } catch { return; }
    if (ev.kind === "result") result = ev.result; else onEvent && onEvent(ev);
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let at;
    while ((at = buf.indexOf("\n\n")) >= 0) { take(buf.slice(0, at)); buf = buf.slice(at + 2); }
  }
  if (buf.trim()) take(buf);
  if (!result) throw new Error("The answer stopped before it finished.");
  return result;
}

export async function call(method, path, body, keepalive = false) {
  const res = await reach(BASE + path, {
    method, headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body), ...(keepalive ? { keepalive } : {}),          // it arrives although the page is closing
  });
  const payload = await res.json().catch(() => null);
  if (!res.ok) throw Object.assign(new Error(why(res, payload)), { status: res.status, body: payload });      // status: a refusal (4xx) is not an outage
  // A 200 that is not JSON is not FunUI answering (the backend restarting, a proxy's page, a route this server does not have):
  // saying so beats every caller failing on "r is null".
  if (payload === null && res.status !== 204) throw Object.assign(new Error(`FunUI did not answer ${path} (it may be restarting, or this page is older than the server: reload the page).`), { status: 502 });
  return payload;
}

/** POST a form. fetch cannot report bytes sent, so use XHR where it exists (browsers) and fetch elsewhere.
 *  Resolves a fetch-like {ok, status, json()}. */
function post(url, form, onFraction) {
  const env = globalThis.__funuiEnvelope;                              // light privacy: the form travels wrapped (see envelope.js)
  return (env ? env.upload(url, form, onFraction) : Promise.resolve(null)).then((done) => done || plainPost(url, form, onFraction));
}
function plainPost(url, form, onFraction) {
  if (typeof XMLHttpRequest === "undefined") return reach(url, { method: "POST", body: form });
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onFraction(e.loaded / e.total); };
    xhr.onerror = () => reject(new Error("the upload was interrupted"));
    xhr.onload = () => resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, statusText: xhr.statusText, json: async () => JSON.parse(xhr.responseText) });
    xhr.send(form);
  });
}

// Facts that only change when the backend does (hardware, node descriptions, presets) are asked for once and remembered. A restart reloads
// the page, which empties this; connecting to another backend empties it here. A failed answer is never kept, and `fresh` asks again.
const kept = new Map();
const once = (key, ask, fresh) => {
  if (!fresh && kept.has(key)) return kept.get(key);
  const got = ask().catch((err) => { kept.delete(key); throw err; });
  kept.set(key, got);
  return got;
};
const forgetKept = () => kept.clear();

export const api = {
  forgetKept,
  pipeline: () => call("GET", "/api/pipeline"),
  editPipeline: (body) => call("POST", "/api/pipeline", body),
  modules: (fresh) => call("GET", `/api/modules${fresh ? "?fresh=1" : ""}`),
  moduleNames: () => call("GET", "/api/modules?names=1").then((m) => m.modules || []),       // the app's own answer: no backend is asked
  releaseModule: (id) => call("POST", "/api/control/release", { id }),
  // Which add-ons the connected backend has is asked once per connection and remembered (an add-on that is not there stays "Not installed"
  // without asking again); an install or a switch answers with the new list, which replaces it. While one is installing it is asked afresh.
  addons: (fresh) => once("addons", () => call("GET", "/api/addons").then((d) => d.addons || []).then((list) => { if (!list.length || list.some((a) => a.state === "pending")) kept.delete("addons"); return list; }), fresh),
  setAddon: (id, enabled, options = {}) => call("POST", "/api/addons", { id, enabled, ...options }).then((d) => d.addons || []).then((list) => { kept.set("addons", Promise.resolve(list)); if (!list.length || list.some((a) => a.state === "pending")) kept.delete("addons"); return list; }),
  extractAudio: (source) => call("POST", "/api/media/extract-audio", source),
  soundToBin: (id, name) => call("PATCH", `/api/media/${encodeURIComponent(id)}`, { bin: true, name }),
  setMediaSubject: (id, subject) => call("PATCH", `/api/media/${encodeURIComponent(id)}`, { subject }),
  readiness: () => call("GET", "/api/readiness"),
  kernelSpeed: () => call("GET", "/api/readiness?speed=1"),
  videoEncoding: () => call("GET", "/api/readiness?encoding=1"),
  encoderFix: (what) => call("POST", "/api/encoder-fix", { what }),
  encoderFixState: () => call("GET", "/api/encoder-fix"),
  speedTest: () => call("POST", "/api/speed-test", {}),
  speedTestState: () => call("GET", "/api/speed-test"),
  describeNodes: (classes, fresh, family = "") => once(`nodes:${family}:${[...classes].sort().join(",")}`, () => call("GET", `/api/nodes?classes=${encodeURIComponent(classes.join(","))}${family ? `&family=${encodeURIComponent(family)}` : ""}${fresh ? "&fresh=1" : ""}`), fresh),
  system: () => once("system", () => call("GET", "/api/system")),
  stats: () => call("GET", "/api/stats"),
  storyMarkers: () => call("GET", "/api/story/markers"),
  saveStoryMarkers: (markers) => call("POST", "/api/story/markers", { markers }),
  storySplit: (text) => call("POST", "/api/story/split", { text }),
  shortcuts: () => call("GET", "/api/shortcuts"),
  saveShortcut: (shortcut, originalName) => call("POST", "/api/shortcuts", { ...shortcut, original_name: originalName }),
  clearShortcuts: () => call("POST", "/api/shortcuts/clear", {}),
  importShortcuts: (data, mode) => call("POST", "/api/shortcuts/import", { data, mode }),
  deleteShortcut: (name) => call("DELETE", `/api/shortcuts/${encodeURIComponent(name)}`),
  findShortcuts: (find, match_case, whole_words) => call("POST", "/api/shortcuts/find", { find, match_case, whole_words }),
  replaceShortcuts: (find, replace, match_case, apply, whole_words) => call("POST", "/api/shortcuts/replace", { find, replace, match_case, apply, whole_words }),
  shortcutPhrases: () => call("GET", "/api/shortcuts/phrases"),
  revolver: () => call("GET", "/api/shortcuts/revolver"),
  setRevolver: (enabled, random) => call("POST", "/api/shortcuts/revolver", { enabled, random }),
  enhancerDefaults: (family = "", picture = false) => once(`enh-defaults:${family}:${picture}`, () => call("GET", `/api/m/conditioning_prompt_enhancer/defaults?${new URLSearchParams({ family, picture: picture ? "1" : "" })}`)),
  enhancerEncoders: () => call("GET", "/api/m/conditioning_prompt_enhancer/encoders"),
  enhancerChat: (body) => call("POST", "/api/m/conditioning_prompt_enhancer/chat", body),
  enhancerRuns: () => call("GET", "/api/m/conditioning_prompt_enhancer/runs"),
  enhancerEngine: () => call("GET", "/api/m/conditioning_prompt_enhancer/engine"),
  enhancerEngineDownload: (source) => call("POST", "/api/m/conditioning_prompt_enhancer/engine/download", { source }),
  enhancerEngineAllowInstall: () => call("POST", "/api/m/conditioning_prompt_enhancer/engine/allow_install", {}),
  enhancerEngineLoad: (source, precision) => call("POST", "/api/m/conditioning_prompt_enhancer/engine/load", { source, precision }),
  enhancerEngineFiles: (repo) => call("GET", `/api/m/conditioning_prompt_enhancer/engine/files?repo=${encodeURIComponent(repo)}`),
  /** What the engine is writing now, or wrote last: { id, kind, label, thinking, answer, status, done }. */
  enhancerLive: () => call("GET", "/api/m/conditioning_prompt_enhancer/engine/live"),
  enhancerEngineModels: () => call("GET", "/api/m/conditioning_prompt_enhancer/engine/models"),
  enhancerEngineDelete: (name) => call("POST", "/api/m/conditioning_prompt_enhancer/engine/delete", { name }),
  enhancerEngineUnload: () => call("POST", "/api/m/conditioning_prompt_enhancer/engine/unload", {}),
  /** The chat answer as it forms: `onEvent` hears {kind: status | thinking | answer | call} pieces; resolves the final result. */
  enhancerChatStream: (body, onEvent) => streamEvents("/api/m/conditioning_prompt_enhancer/chat_stream", body, onEvent),
  /** {running, questions}: whether a request of a conversation is being answered, and how many questions it waits with. */
  enhancerChatState: (conversation) => call("GET", `/api/m/conditioning_prompt_enhancer/chat_state?conversation=${encodeURIComponent(conversation)}`),
  /** Follow the request of a conversation that is still running, after the page was refreshed: `onEvent` hears {kind: begin, ...} and then everything written so far and after; resolves its result, or null when nothing runs. */
  enhancerChatAttach: (conversation, onEvent) => streamEvents(`/api/m/conditioning_prompt_enhancer/chat_attach?conversation=${encodeURIComponent(conversation)}`, undefined, onEvent),
  /** Stop what the model is doing for a conversation (the stream of that request ends with a "stopped" result). */
  enhancerChatStop: (conversation) => call("POST", "/api/m/conditioning_prompt_enhancer/chat_stop", { conversation }),
  /** Forget a helper conversation on the server: its saved turns, its finished request, anything still running. */
  enhancerChatClear: (conversation) => call("POST", "/api/m/conditioning_prompt_enhancer/chat_clear", { conversation }),
  /** The person's answer to a rule change the model proposed. */
  enhancerBriefingAnswer: (id, text) => call("POST", "/api/m/conditioning_prompt_enhancer/briefing_answer", { id, text: text || "" }),
  enhancerEditDecision: async (id, allow, failed = "", told = undefined) => {          // the answer to a question reaches the Helper, or says it did not: one more try after a failed send
    const send = () => call("POST", "/api/m/conditioning_prompt_enhancer/edit_decision", { id, allow: !!allow, failed: String(failed || ""), ...(told ? { told: told.text, scenes: told.scenes, timeline: told.timeline } : {}) });
    try { return await send(); } catch (_) {
      await new Promise((r) => setTimeout(r, 1500));
      const again = await send();
      return again && again.ok === false ? { ok: true, unsure: true } : again;          // the first send may have got through: "already answered" is not "too late"
    }
  },
  rateShotCamera: (promptId, rating, axis, faults) => call("POST", "/api/m/conditioning_shot_camera/rating", { job: promptId, rating, axis: axis || null, faults }),
  rateTaste: (promptId, rating, axis, faults, marks, grade) => call("POST", "/api/m/taste/rate", { prompt_id: promptId, rating, axis: axis || null, faults, marks, grade }),
  shotMemory: (key) => call("GET", `/api/m/conditioning_shot_camera/memory?key=${encodeURIComponent(key || "")}`),
  forgetShotMemory: (kind, name, key) => call("POST", `/api/m/conditioning_shot_camera/forget?key=${encodeURIComponent(key || "")}`, { kind, name }),
  tasteKeys: () => call("GET", "/api/m/taste/keys"),
  torchBuild: () => call("GET", "/api/m/loader_diffusion_model/torch"),
  vedaState: () => call("GET", "/api/m/loader_diffusion_model/veda"),
  vedaDownload: (id) => call("POST", "/api/m/loader_diffusion_model/veda/download", { id }),
  blockInfluence: (key) => call("GET", `/api/m/block_influence/status?key=${encodeURIComponent(key || "default")}`),
  blockInfluenceGroups: (key) => call("GET", `/api/m/block_influence/groups?key=${encodeURIComponent(key || "default")}`),
  clearBlockInfluence: (key) => call("POST", "/api/m/block_influence/clear", { key: key || "default" }),
  blockInfluenceExportUrl: (key) => `${BASE}/api/m/block_influence/export?key=${encodeURIComponent(key || "default")}`,
  blockMap: () => call("GET", "/api/m/block_map/status"),
  setBlockMap: (on) => call("POST", "/api/m/block_map/enabled", { enabled: !!on }),
  clearBlockMap: () => call("POST", "/api/m/block_map/clear", {}),
  setBlockInfluence: (on) => call("POST", `/api/m/block_influence/enabled?key=default`, { enabled: !!on }),
  libraryFiles: () => call("GET", "/api/files"),
  deleteLibraryFile: (name) => call("DELETE", `/api/files/${encodeURIComponent(name)}`),
  caches: () => call("GET", "/api/caches"),
  deleteCache: (id) => call("DELETE", `/api/caches/${encodeURIComponent(id)}`),
  tasteKindsOf: (name) => call("GET", `/api/m/taste/keys/${encodeURIComponent(name)}/kinds`),
  clearTasteKind: (name, kind) => call("DELETE", `/api/m/taste/keys/${encodeURIComponent(name)}/kinds/${encodeURIComponent(kind)}`),
  deleteTasteKey: (name) => call("DELETE", `/api/m/taste/keys/${encodeURIComponent(name)}`),
  tasteKeyUrl: (name) => `${BASE}/api/m/taste/keys/${encodeURIComponent(name)}/export`,
  /** The zip as the raw body; `exists: true` comes back (not thrown) when the name is taken and `overwrite` was not asked. */
  async importTasteKey(name, file, overwrite) {
    const res = await reach(`${BASE}/api/m/taste/keys/import?name=${encodeURIComponent(name)}${overwrite ? "&overwrite=1" : ""}`, { method: "POST", body: file });
    const payload = await res.json().catch(() => null);
    if (res.status === 409) return { exists: true };
    if (!res.ok) throw new Error((payload && payload.why) || `HTTP ${res.status}`);
    return payload;
  },
  /** What a videos file of this project would hold -> { files, size, missing, beside (where Auto-save videos keeps one) }. */
  projectVideos: (id) => call("GET", `/api/projects/${encodeURIComponent(id)}/videos-file`),
  projectVideosUrl: (id) => `${BASE}/api/projects/${encodeURIComponent(id)}/videos-file?download=1`,
  /** The zip as the raw body: its files go into place -> { files, project }. `withProject`: its project file was chosen too. */
  async importProjectVideos(file, withProject) {
    const res = await reach(`${BASE}/api/projects/import-videos${withProject ? "?alone=0" : ""}`, { method: "POST", body: file });
    const payload = await res.json().catch(() => null);
    if (!res.ok) throw new Error(((payload && payload.problems) || [])[0] || `HTTP ${res.status}`);
    return payload;
  },
  // LoRA training (the add-on module): training sets, rated results, taggers, and a run.
  trainState: () => call("GET", `${TRAIN}/state`),
  trainSets: () => call("GET", `${TRAIN}/sets`),
  trainCreateSet: (name) => call("POST", `${TRAIN}/sets`, { name }),
  trainSet: (name) => call("GET", `${TRAIN}/sets/${encodeURIComponent(name)}`),
  trainSaveSet: (name, doc, keepalive) => call("PUT", `${TRAIN}/sets/${encodeURIComponent(name)}`, doc, keepalive),
  trainDeleteSet: (name) => call("DELETE", `${TRAIN}/sets/${encodeURIComponent(name)}`),
  trainAdd: (name, entries) => call("POST", `${TRAIN}/sets/${encodeURIComponent(name)}/add`, { entries }),
  trainClips: (srcs) => call("POST", `${TRAIN}/clips`, { srcs }),
  trainRated: (include) => call("GET", `${TRAIN}/rated${include && include.length ? `?include=${encodeURIComponent(include.join(","))}` : ""}`),
  trainTaggers: () => call("GET", `${TRAIN}/taggers`),
  trainDownloadTagger: (tagger) => call("POST", `${TRAIN}/taggers/download`, { tagger }),
  trainRemoveTagger: (tagger) => call("POST", `${TRAIN}/taggers/remove`, { tagger }),
  trainAutotag: (body) => call("POST", `${TRAIN}/autotag`, body),
  trainAutotagState: () => call("GET", `${TRAIN}/autotag`),
  trainAutotagTaken: () => call("POST", `${TRAIN}/autotag/taken`, {}),
  trainAutotagCancel: () => call("POST", `${TRAIN}/autotag/cancel`, {}),
  trainPlan: (set, slots, settings) => call("POST", `${TRAIN}/plan`, { set, slots, settings }),
  soundPeaks: (query) => call("GET", `/api/m/render/peaks?${query}`),
  trainStart: (request) => call("POST", `${TRAIN}/start`, { request }),
  trainRun: (since) => call("GET", `${TRAIN}/run?since=${since || 0}`),
  trainPause: () => call("POST", `${TRAIN}/run/pause`, {}),
  trainStop: () => call("POST", `${TRAIN}/run/stop`, {}),
  trainRuns: () => call("GET", `${TRAIN}/runs`).then((d) => d.runs || []),
  trainRunRecord: (id) => call("GET", `${TRAIN}/runs/${encodeURIComponent(id)}`),
  trainLoraUrl: (id, file) => `${BASE}${TRAIN}/runs/${encodeURIComponent(id)}/lora${file ? `?file=${encodeURIComponent(file)}` : ""}`,
  trainForgetRun: (id) => call("DELETE", `${TRAIN}/runs/${encodeURIComponent(id)}`),
  upscaleModels: () => call("GET", "/api/m/render/upscale_models"),
  /** The upscale is a background job of FunUI, not a queued prompt. -> {job_id}. */
  upscale: (media, model, rtx, projectId) => call("POST", "/api/m/render/upscale", { client: clientId(), project_id: projectId || "", media: { filename: media.filename, subfolder: media.subfolder || "", type: media.type === "temp" ? "temp" : "output" }, model, ...(rtx ? { rtx_options: rtx } : {}) }),
  upscaleBusy: () => call("GET", "/api/m/render/upscale_busy"),
  toolJobs: () => call("GET", "/api/m/render/tool_jobs"),
  /** The Upscale ("upscale") or Interpolate ("interpolate") jobs whose page is gone: [{job_id, media, project_id}]. They are this page's from here on. */
  toolJobsLeft: (tool) => call("POST", "/api/m/render/tool_jobs/left", { client: clientId(), tool }).then((d) => d.jobs || []),
  /** This page has the end of the job: nobody else needs it. */
  toolJobTold: (id) => call("POST", `/api/m/render/tool_jobs/${encodeURIComponent(id)}/told`, {}),
  stopToolJobs: () => call("POST", "/api/m/render/tool_jobs/stop", {}),
  upscaleJob: (id) => call("GET", `/api/m/render/upscale/${encodeURIComponent(id)}`),
  /** The Stop button for Upscale and Interpolate jobs (Upscale's route; Interpolate has its own below). -> {stopped} */
  stopJob: (id) => call("POST", `/api/m/render/jobs/${encodeURIComponent(id)}/stop`),
  stopInterpolateJob: (id) => call("POST", `/api/m/interpolate/jobs/${encodeURIComponent(id)}/stop`),
  refsheetMake: (body) => call("POST", "/api/m/refsheet/make", body),
  frameGeneration: () => call("GET", "/api/m/interpolate/frame_generation"),
  /** Interpolation is a background job of FunUI, not a queued prompt. -> {job_id}. */
  interpolate: (media, options, projectId) => call("POST", "/api/m/interpolate/run", { client: clientId(), project_id: projectId || "", media: { filename: media.filename, subfolder: media.subfolder || "", type: media.type === "temp" ? "temp" : "output" }, options }),
  interpolateJob: (id) => call("GET", `/api/m/interpolate/jobs/${encodeURIComponent(id)}`),
  /** Whether the app's queue holds a run of this project (queued from any tab). Unreadable: false, the queue decides. */
  async projectQueued(projectId) {
    try {
      const q = await (await fetch(`${BASE}/api/run/queue`, { signal: AbortSignal.timeout(5000) })).json();      // a stalled server: not a hang
      return [...(q.running || []), ...(q.pending || [])].some((r) => ((r || {}).extra || {}).funui_project_id === projectId);
    } catch { return false; }
  },
  renderLibrary: () => call("GET", "/api/m/render/library"),
  /** Which of these renders have no file any more. -> {known, gone: [indices]} */
  rendersGone: (media) => call("POST", "/api/m/render/gone", { media }),
  tail: (pid, body) => call("POST", `/api/m/render/projects/${encodeURIComponent(pid)}/tail`, body),
  lastFrame: (pid, body) => call("POST", `/api/m/render/projects/${encodeURIComponent(pid)}/last-frame`, body),
  /** The settings a video holds, laid over these stations -> { slots, missing, project }. `file`: { filename, subfolder, type }, or { media_id } of a file in the bin. */
  recipe: (file, slots) => call("POST", "/api/recipe", { file, slots }),
  carryLog: (pid, body) => call("POST", `/api/m/render/projects/${encodeURIComponent(pid)}/carry-log`, body),
  suggestionStats: () => call("GET", "/api/shortcuts/suggestion_stats"),
  expandPrompt: (body) => call("POST", "/api/prompt/expand", { ...body, seed: 1 }),
  backendStorage: () => call("GET", "/api/backend/storage"),
  cleanBackendStorage: () => call("POST", "/api/backend/storage/clean", {}),
  git: (action, body) => call("POST", `/api/git/${action}`, body || {}),
  health: () => call("GET", "/api/health"),
  /** `known`: what the app knows now, without asking a backend that may be slow to answer. */
  backend: (known = false) => call("GET", `/api/backend${known ? "?known=1" : ""}`),
  backendConnect: (target) => { forgetKept(); return call("POST", "/api/backend", target).finally(forgetKept); },
  backendConnectCancel: () => call("POST", "/api/backend/connect/cancel", {}),
  backendDisconnect: () => { forgetKept(); return call("DELETE", "/api/backend").finally(forgetKept); },
  backendSearch: () => call("POST", "/api/backend/search"),
  backendReconnect: () => { forgetKept(); return call("POST", "/api/backend", { reconnect: true }).finally(forgetKept); },
  /** `what`: cancel, again or here (switch to the backend on this computer). */
  backendLost: (what) => { forgetKept(); return call("POST", "/api/backend/lost", { do: what }).finally(forgetKept); },
  backendForget: () => { forgetKept(); return call("POST", "/api/backend/forget"); },
  backendStop: (dropQueue = false) => call("POST", "/api/backend/stop", { drop_queue: dropQueue }),
  quit: () => call("POST", "/api/quit"),
  requirements: () => call("POST", "/api/requirements"),
  torchPlan: () => call("GET", "/api/m/loader_diffusion_model/torch/plan"),
  torchSwap: (tag) => call("POST", "/api/m/loader_diffusion_model/torch/swap", tag ? { tag } : {}),
  torchSwapState: () => call("GET", "/api/m/loader_diffusion_model/torch/swap"),
  gitFull: () => call("GET", "/api/git/status"),
  gitBackend: () => call("GET", "/api/git/backend"),
  gitBackendSwitch: () => call("POST", "/api/git/backend/switch", {}),
  gitStatus: () => call("GET", "/api/git/status?remote=0"),
  media: () => call("GET", "/api/media"),
  mediaSeconds: (id) => call("GET", `/api/media/${encodeURIComponent(id)}/seconds`),
  mediaSyncRun: () => call("POST", "/api/media/sync/run"),
  mediaSync: () => call("GET", "/api/media/sync"),          // where each bin file is: only here, on both, only on the backend
  renameMedia: (id, name) => call("PATCH", `/api/media/${encodeURIComponent(id)}`, { name }),
  setMediaTags: (id, tags) => call("PATCH", `/api/media/${encodeURIComponent(id)}`, { tags }),
  deleteMedia: (id) => call("DELETE", `/api/media/${encodeURIComponent(id)}`),
  /** Upload files as media, one request each so one refusal (too big, wrong type) does not sink the rest.
   *  Resolves {media, problems}. Not JSON, so not through call(). */
  async uploadMedia(files, onProgress) {       // onProgress(done, total, name, fraction) before each file, then again as bytes go out
    const out = { media: [], problems: [] };
    let done = 0;
    for (const file of files) {
      const at = done++;
      if (onProgress) onProgress(at, files.length, file.name, 0);
      const form = new FormData();
      form.append("file", file, file.name);
      try {
        const res = await post(`${BASE}/api/media`, form, (f) => onProgress && onProgress(at, files.length, file.name, f));
        const payload = await res.json().catch(() => null);
        if (!res.ok) throw Object.assign(new Error(why(res, payload)), { status: res.status, body: payload });      // status: a refusal (4xx) is not an outage
        out.media.push(...(payload.media || [])); out.problems.push(...(payload.problems || []));
      } catch (err) { out.problems.push(`${file.name}: ${err.message}`); }
    }
    return out;
  },
};
