// Enhance: a language model rewrites the finished prompt before it is encoded. These are the inputs of the pipeline's
// enhancer node, edited through the shared pipeline state; off, or on failure, the prompt runs as typed.
import { madeBy, ownRuns } from "../../shell/chatkit.js";
import { composer as c } from "../../composer/composer.js";
import { RATING_PREFIX } from "../rating/choices.js";
import { pickFiles } from "./repo_pick.js";
import { withEnhancer } from "./add_enhancer.js";

const NODE = "FunUIEnhancePrompt";
const DIALS = [["temperature", 0.7, 0, 2, 0.05, "Higher gives more varied wording, lower more predictable."], ["top_p", 0.92, 0, 1, 0.01, "Picks only among the likeliest words whose chances add up to this share."],
  ["top_k", 50, 1, 1000, 1, "Picks only among this many likeliest words."], ["min_p", 0.05, 0, 1, 0.01, "Drops words much less likely than the likeliest one; higher drops more."],
  ["repetition_penalty", 1.3, 1, 2, 0.05, "Above 1 discourages repeating words."], ["presence_penalty", 0, 0, 2, 0.05, "Above 0 discourages words already used."]];

const DIAL_LABEL = { temperature: "Temperature", top_p: "Top p", top_k: "Top k", min_p: "Min p", repetition_penalty: "Repetition penalty", presence_penalty: "Presence penalty" };

export function enhance(app, own) {
  const ps = app.pipeline, page = c.region.stack({ gap: "sm" });
  let defaults = null, last = null, alive = true, engine = { phase: "idle", message: "", downloaded: 0, total: 0 }, poll = 0, encoders = { files: [], families: [] }, repoFiles = { repo: "", files: [], why: "" }, downloads = [], statusHint = null, loadPick = "", liveFlag = null, folds = {}, writing = null, tick = 0, watchUntil = 0;
  own(() => { alive = false; clearTimeout(poll); clearTimeout(tick); });
  const liveOn = () => { if (liveFlag === null) { try { liveFlag = localStorage.getItem("fp.enhance.live") === "1"; } catch { liveFlag = false; } } return liveFlag; };
  const pickNow = () => { const typed = String((((slot() || {}).inputs) || {}).engine_model || ""); const hit = downloads.find((m) => (m.source || m.name.replace("__", "/")) === loadPick) || downloads.find((m) => m.source === typed); return hit ? (hit.source || hit.name.replace("__", "/")) : ""; };
  const gb = (n) => `${(n / 2 ** 30).toFixed(1)} GB`;
  const engineLine = () => {
    const base = ({ idle: "Not loaded yet. It loads the first time it is used, or press Load model.", loading: `Loading… ${engine.message || ""}`, ready: engine.busy && engine.busy.stage ? `${engine.busy.stage}${engine.busy.tokens ? `: ${engine.busy.tokens} tokens` : engine.busy.prompt ? ` (${engine.busy.prompt} tokens)` : ""}, ${engine.busy.seconds}s` : `Ready: ${engine.message || ""}`,
      error: `Could not load: ${engine.message || ""}` })[engine.phase] || "";
    const ld = engine.loading, dl = engine.download;
    return [base, engine.phase === "loading" ? "" : ld ? `Loading ${ld.label}: ${ld.message}` : "", dl ? `Downloading ${dl.label}: ${gb(dl.downloaded || 0)}${dl.total ? ` of ${gb(dl.total)}` : ""}` : "", engine.load_error || ""].filter(Boolean).join(" ");
  };
  // A load that wants something installed on the backend (llama.cpp for a GGUF model, CUDA parts) stops and says so; nothing is installed
  // until the person says yes here, and the progress then goes to the corner Notices card.
  let askedFor = "", note = null, installing = false, dismissed = false;
  const followInstall = (r) => {
    const need = r.install_needed;
    if (!need) askedFor = "";
    if (need && askedFor !== need.what) {
      askedFor = need.what;
      c.modal.choice({ title: "Install on the backend?", subtitle: `To run this model the backend needs to install ${need.what}. Agreeing allows two things, both on the backend and not on this computer: 1) Python packages. 2) If no ready-made version fits the card, system packages with apt (the CUDA toolkit, a few GB) and building llama.cpp from source. It may take several minutes.`, items: [
        { id: "yes", label: "Install", hint: "Installs it now and loads the model afterwards." },
        { id: "no", label: "Cancel", hint: "Nothing is installed; the model stays unloaded." }] }).result.then(async (how) => {
        if (how !== "yes") return;          // declined: not asked again until the person presses Load model again or the backend no longer needs it
        installing = true;
        try { await app.api.enhancerEngineAllowInstall(); } catch (err) { installing = false; c.toast.warn({ text: `Could not start the install: ${err.message}` }); return; }
        refreshEngine();
      });
    }
    const working = installing && (r.phase === "loading" || r.loading);
    const text = (r.loading && r.loading.message) || r.message || "working";
    if (working && !dismissed) {
      if (note) note.update({ title: "Installing for the Prompt enhancer", text }); else note = c.notice.post({ id: "enhancer-install", tone: "info", title: "Installing for the Prompt enhancer", text, onClose: () => { note = null; dismissed = true; } });
    } else if (note) { note.remove(); note = null; }
    if (installing && !working && !r.install_needed && !r.loading) { installing = false; dismissed = false; }
  };
  const refreshEngine = () => app.api.enhancerEngine().then((r) => {
    const changed = JSON.stringify(r) !== JSON.stringify(engine);
    const was = engine.phase, hadDownload = Boolean(engine.download);
    const inPlace = changed && r.phase === was && Boolean(r.loading) === Boolean(engine.loading) && Boolean(r.download) === Boolean(engine.download) && statusHint && statusHint.node.isConnected;      // a counter ticking, not a new state: the line alone moves
    engine = r;
    followInstall(r);
    if ((hadDownload && !r.download) || (changed && !r.download && /downloaded|download failed/.test(r.message || ""))) refreshDownloads();
    if (inPlace) statusHint.node.textContent = engineLine();
    else if (changed && alive && !app.dom.typingIn(page.node)) draw();
    clearTimeout(poll);
    if (alive) { poll = setTimeout(refreshEngine, r.download || r.loading || r.phase === "loading" || Date.now() < watchUntil || (r.busy && r.busy.stage) ? 1000 : 5000); if (poll && poll.unref) poll.unref(); }     // keeps watching: a model that works or loads in the background shows it here
  }).catch(() => {});
  // The weight files of the typed Hugging Face repo, so one of them can be picked (an fp8 file without the bf16 ones).
  const repoOf = (v) => { const m = /^([\w.-]+\/[\w.-]+)(?:::([^@]+))?(?:@(.+))?$/.exec(String(v || "").trim()); return m ? { repo: m[1], file: m[2] || "", base: m[3] || "" } : null; };
  const listRepo = (v) => { const r = repoOf(v); if (!r || r.repo === repoFiles.repo) return; repoFiles = { repo: r.repo, files: [], why: "Looking…" }; Promise.resolve().then(() => app.api.enhancerEngineFiles(r.repo)).then((x) => { if (repoFiles.repo === r.repo) { repoFiles = { repo: r.repo, files: x.files || [], why: x.why || "" }; if (alive && !app.dom.typingIn(page.node)) draw(); } }).catch(() => {}); };
  const refreshDownloads = () => Promise.resolve().then(() => app.api.enhancerEngineModels()).then((r) => { downloads = r.models || []; if (alive && !app.dom.typingIn(page.node)) draw(); }).catch(() => {});
  const forget = async (m) => {
    if (!(await c.modal.dialogue({ title: "Delete downloaded model", message: `Delete ${m.name.replace("__", "/")} (${gb(m.size)}) from disk? It downloads again the next time it is used.${m.loaded ? " It is loaded now and will be unloaded." : ""}`, tone: "danger", confirmLabel: "Delete" }).result)) return;
    try { await app.api.enhancerEngineDelete(m.name); } catch (e) { c.toast.warn({ text: `Could not delete: ${e.message}` }); }
    refreshEngine(); refreshDownloads();
  };
  const setMany = async (inputs) => { const sl = slot(); if (sl) { await ps.save({ inputs: { [sl.id]: inputs } }); draw(); } };
  const slot = () => (ps.slots() || []).find((s) => s.node === NODE) || null;
  const set = async (name, value) => { const sl = slot(); if (sl) { await ps.save({ inputs: { [sl.id]: { [name]: value } } }); draw(); } };
  const continuityOn = () => { const k = (ps.currentValues && ps.currentValues() || {}).continuity; return Boolean(k) && k.carry !== false; };      // hidden while Continuity is not there or not carrying the frame
  const field = (label, control, hint, under, place) => c.field.default({ label, control, hint, under, place });
  const num = (label, v, lo, hi, step, name, hint, disabled, under) => field(label, c.number.md({ label, value: v, min: lo, max: hi, step, ...(Number.isInteger(step) ? { precision: 0 } : {}), disabled, onChange: (x) => set(name, x) }), hint, under);

  function readout(on) {
    const now = writing && !writing.done ? [c.hint.default({ text: writing.status || `Writing: ${writing.label}` }),
      ...(writing.thinking ? [c.collapsible.default({ label: "Thinking", open: true, body: c.code.block({ text: writing.thinking, label: "Thinking" }) })] : []), ...(writing.answer ? [c.code.block({ text: writing.answer, label: "Rewrite so far" })] : [])] : [];
    if (!last) return [...now, c.hint.default({ text: "Nothing yet. The rewrite of a run shows here." })];
    const part = (title, body) => (body ? c.collapsible.default({ label: title, body: c.code.block({ text: body, label: title }) }) : null);
    // While the enhancer is off it does not run, so the last rewrite below is an older one: say so, or it reads as what the video model got.
    const stale = on === false ? c.banner.warn({ text: "The enhancer is off: prompts go to the video model exactly as typed. The rewrite below is the last one made while it was on." }) : null;
    return [...now, stale, c.hint.default({ text: last.status || "" }), part("Before", last.before),
      c.field.default({ label: "After (what the video model got)", control: c.text.sm({ text: last.after || "" }) }), part("Sent to the rewriting model (its instructions, history and your prompt)", last.sent)].filter(Boolean);
  }
  // Everything the model is told, in the order a request meets it. `dflt`: what an empty field means.
  const PROMPTS = [
    ["instructions", "Rewrite instructions", "What the model does with each prompt. The Style above decides the built-in text.", 6, () => (defaults ? (defaults.styles || {})[styleNow()] || defaults.instructions : "")],
    ["request_prompt", "Which part is the prompt", "Tells the model which part of the request is the prompt to rewrite. Sent when a dictionary, a comment, a rating or an answer stands beside the prompt.", 3],
    ["fixed_prompt", "Fixed text around it", "Tells the model what the global prefix and postfix say, so it writes for the whole prompt.", 4, null, "own"],
    ["reference_intro", "Reference intro", "Opens the lorebook and shortcut entries sent along with a prompt.", 3, () => (defaults ? defaults.reference_intro : "")],
    ["briefing_prompt", "Briefing question", "How the model decides on the one question it may ask you before a rewrite.", 4, null, "brief"],
    ["conversation_prompt", "Conversation, plain encoders", "Sent with the earlier turns to an encoder that takes no chat turns.", 5, null, "chat"],
    ["turns_prompt", "Conversation, Gemma 4", "Sent to a model that takes real chat turns.", 5, null, "chat"],
    ["rating_prefix", "Rating line opening", "The words in front of the rating when Pass the rating is on.", 2, () => RATING_PREFIX, "rate"],
    ["chat_prompt", "Chat answers", "Send in the Chat tab: how the model answers you.", 5, null, "talk"],
    ["edit_prompt", "Editing its own rules", "Tells the chat model it can read and propose changes to its own rules; [[RULES_SHEET]] is the list.", 5, null, "edit"],
    ["edit_text_prompt", "Editing its own rules, no tool calls", "Sent instead of the one above to a model that has no tool calls.", 5, null, "edit"],
    ["refine_prompt", "Self-check", "What the model is told in each self-check pass over its own rewrite.", 5, null, "refine"],
    ["notes_prompt", "Notes rule", "How the model adds and drops Notes in a chat answer. The Helper gets it too.", 5, null, "helper"],
    ["compact_prompt", "Conversation notes", "What the model that shortens a long conversation is told.", 6, null, "sum"],
    ["helper_prompt", "Helper", "What the Helper is told about its work. [[PROJECT_SHEET]] is your project as it stands, [[RULES_SHEET]] the prompts it may change, [[MACRO_LIST]] the macros below.", 8, null, "helper"],
    ["helper_text_prompt", "Helper, no tool calls", "Added for a model that has no tool calls. [[TOOL_LIST]] is every tool with its arguments.", 5, null, "helper"],
    ["helper_compact_prompt", "Helper conversation notes", "What the model that shortens a long conversation with the Helper is told.", 6, null, "sum"]];
  const styleNow = () => { const x = (slot() && slot().inputs) || {}; return x.style || "default"; };
  function draw() {
    if (!alive) return;
    const box = scroller(page.node), top = box ? box.scrollTop : 0;
    paint();
    if (box && box.scrollTop !== top) box.scrollTop = top;       // a redraw never throws the page back to the top
  }
  const scroller = (n) => { for (let e = n && n.parentElement; e; e = e.parentElement) if (e.scrollHeight > e.clientHeight && /(auto|scroll)/.test((e.ownerDocument.defaultView.getComputedStyle(e) || {}).overflowY || "")) return e; return null; };
  function paint() {
    const sl = slot();
    if (!sl) {
      const plan = withEnhancer(ps.slots());
      return page.set([c.emptyState.default({ icon: "pencil", title: "No prompt enhancer here", hint: plan.why || "This pipeline has none. Add one and it is wired in front of the prompt, off until you switch it on.",
        action: plan.slots ? c.button.md({ label: "Add enhancer", tone: "primary", onClick: async () => { const res = await ps.edit({ slots: plan.slots }); if (res && res.refused && res.refused.length) c.toast.warn({ text: `Could not add the enhancer: ${res.refused[0]}` }); } }) : undefined })]);
    }
    const v = sl.inputs || {}, val = (n, d) => (v[n] === undefined ? d : v[n]);
    const on = val("enabled", false), greedy = val("greedy", false);
    const styles = defaults && defaults.styles ? Object.keys(defaults.styles) : ["default", "dynamic"], style = styles.includes(val("style", "default")) ? val("style", "default") : "default";
    // A setting that hangs on another is greyed out, not hidden, while that one is off: `dep` names what it hangs on.
    const engineSet = Boolean(String(val("engine_model", "")).trim() || val("encoder_file", "")), chat = val("to_chat", false), sum = val("compact", true), rate = val("pass_rating", false), pic = val("use_image", true), cont = continuityOn();
    const live = { own: val("scope", "whole") === "own", chat, rate: chat && rate, talk: chat && engineSet, edit: chat && engineSet && val("self_edit", false), refine: val("refine_passes", 0) > 0, brief: val("briefing", false), helper: true, sum };
    const CHAT = ["talk", "edit", "helper", "sum"];      // prompts the Chat tab and the Helper use: not tied to the enhancer's own switch
    const off = (...needs) => !on || needs.some((n) => !n);
    const free = (...needs) => needs.some((n) => !n);            // the model itself (pick, download, load), and what the Chat tab and the Helper write with, work with the enhancer off
    const toggle = (label, hint, name, dflt, disabled, under) => c.toggle.default({ label, hint, checked: val(name, dflt), disabled, under, onChange: (x) => set(name, x) });
    const download = () => app.api.enhancerEngineDownload(val("engine_model", "")).then((r) => {
      watchUntil = Date.now() + 15000;
      if (r && r.started === false) c.toast.warn({ text: "Not started: a download is still running. Try again when it ends." });
      refreshEngine(); refreshDownloads();
    }).catch((e) => c.toast.warn({ text: `Could not start downloading: ${e.message}` }));
    const load = () => {
      askedFor = "";
      const src = pickNow() || val("engine_model", "");
      if ((downloads.find((m) => (m.source || m.name.replace("__", "/")) === src) || {}).loaded && engine.phase === "ready") return c.toast.info({ text: "That model is already loaded." });
      return (pickNow() ? set("engine_model", src) : Promise.resolve()).then(() => app.api.enhancerEngineLoad(src, val("precision", "auto")))
        .then(() => { watchUntil = Date.now() + 15000; return refreshEngine(); }).catch((e) => c.toast.warn({ text: `Could not start loading: ${e.message}` }));
    };
    const group = (id, label, summary, rows, dflt = false) => c.inset.fold({ label, summary, open: folds[id] ?? dflt, onToggle: (o) => { folds[id] = o; }, rows: rows.filter(Boolean) });
    // What each group says while it is closed: its main choice.
    const count = (name) => String(val(name, "")).split(/\r?\n/).filter((x) => x.trim()).length, some = (n, one) => (n ? `${n} ${one}${n > 1 ? "s" : ""}` : "");
    const thinks = [val("thinking", false) && "rewrites", chat && val("thinking_comments", true) && "comments", chat && val("thinking_chat", true) && "chat", val("thinking_helper", true) && "Helper"].filter(Boolean);
    const own = PROMPTS.filter(([n]) => String(val(n, "")).trim()).length;
    const nameOf = (source) => String(source || "").replace(/^comfy:/, "").split(/::|@/)[0].split("/").pop();
    const modelName = nameOf(val("engine_model", "") || val("encoder_file", "")), serving = engine.phase === "ready" ? nameOf(engine.source) : "";      // a request uses the loaded model, whatever is typed
    const modelState = engine.download ? "downloading" : engine.loading || engine.phase === "loading" ? "loading" : engine.phase === "ready" ? "ready" : engine.phase === "error" ? "could not load" : "not loaded";
    page.set([
      c.inset.group({ rows: [toggle("Enhance prompt", "A language model rewrites the finished prompt before the video is made. Off or failed, your prompt is used as typed. What stays usable below while this is off also serves the Chat tab and the Helper.", "enabled", false, false)] }),
      group("model", "Engine model", engineSet ? (serving && serving !== modelName ? `${serving} · ready, ${modelName} · not loaded` : `${modelName} · ${modelState}`) : "None chosen", [
      field("Engine model", c.input.sm({ label: "Engine model", value: val("engine_model", ""), placeholder: "owner/name on Hugging Face, or a folder", disabled: free(), onCommit: (x) => { set("engine_model", x.trim()); refreshEngine(); } }),
        "Runs a model from Hugging Face or a folder inside FunUI. The first use downloads it, and a GGUF file writes fastest. Ternary GGUF models also need git and cmake on this machine."),
      field("From the backend's list", c.select.md({ label: "From the backend's list", value: String(val("engine_model", "")).startsWith("comfy:") ? String(val("engine_model", "")).slice(6).split("@")[0] : (String(val("engine_model", "")).trim() ? "" : String(val("encoder_file", ""))), disabled: free(), options: [{ value: "", label: "None" }, ...encoders.files.map((f) => ({ value: f, label: f }))], onChange: (x) => { setMany({ engine_model: x ? `comfy:${x}` : "", encoder_file: "" }).then(refreshEngine); } }),
        "Uses a text encoder file from the backend's models list as the engine model. Its config and tokenizer are downloaded from Hugging Face once; add @owner/name to the model above if the right one is not found.", false, "below"),
      ...(() => { const r = repoOf(val("engine_model", "")); if (r) listRepo(val("engine_model", "")); const sel = r && repoFiles.repo === r.repo ? repoFiles.files : [];
        const picked = r ? r.file.split("|").filter(Boolean) : [];
        const choose = (name, on) => { const next = pickFiles(sel.map((f) => f.name), picked, name, on); set("engine_model", next.length ? `${r.repo}::${next.join("|")}${r.base ? `@${r.base}` : ""}` : r.repo).then(refreshEngine); };
        const have = (f) => downloads.some((m) => String(m.source || "").startsWith(`${r.repo}::${f.name}`));
        const rows = (list) => c.region.stack({ gap: "xs", children: list.map((f) => c.checkboxRow.default({ label: `${f.name} (${gb(f.size)})${have(f) ? ", downloaded" : ""}`, checked: picked.includes(f.name), disabled: free(), onChange: (x) => choose(f.name, x) })) });
        const listed = Boolean(r) && (sel.length > 0 || Boolean(r.file));
        return [
          (statusHint = c.hint.default({ text: engineSet ? engineLine() : "No model chosen: nothing is rewritten. Type an Engine model above, or pick one from the backend's list." })),
          c.label.section({ text: "Download" }),
          ...(listed ? [c.hint.default({ text: "Nothing checked downloads the whole repo. Pick one model file (a new pick replaces it) and its mmproj for pictures. Only missing files download." }), rows(sel)] : []),
          c.toolbar.default({ items: [c.button.sm({ label: "Download", tone: "ghost", title: "Download the model's files only (the checked ones); nothing is loaded into memory and the loaded model stays", disabled: free(engineSet) || Boolean(engine.download), onClick: download })] }),
          c.label.section({ text: "Load" }),
          ...(downloads.length ? [c.hint.default({ text: "Check the model to load. The loaded model keeps working until the new one's files are ready, then it is unloaded first." }),
            c.region.stack({ gap: "xs", children: downloads.map((m) => { const src = m.source || m.name.replace("__", "/"); return c.checkboxRow.default({ label: `${m.name.replace("__", "/")}: ${gb(m.size)}${m.loaded ? " (loaded)" : ""}`, checked: pickNow() === src, disabled: free(), onChange: (x) => { loadPick = x ? src : ""; draw(); } }); }) })]
            : [c.hint.default({ text: "Nothing is downloaded yet. Loading downloads the model typed above first." })]),
          c.toolbar.default({ items: [c.button.sm({ label: "Load model", disabled: free(engineSet || pickNow()) || Boolean(engine.loading), onClick: load }),
            c.button.sm({ label: "Delete", tone: "ghost", title: "Remove the checked model's downloaded files from disk", disabled: !pickNow() || Boolean(engine.loading), onClick: () => forget(downloads.find((m) => (m.source || m.name.replace("__", "/")) === pickNow())) }),
            c.button.sm({ label: "Unload", tone: "ghost", title: "Free the memory the loaded model takes", disabled: free(engineSet) || engine.phase !== "ready", onClick: () => app.api.enhancerEngineUnload().then(refreshEngine) })] })]; })(),
      ], !engineSet),
      group("spd", "Speed", { bf16: "bf16", fp8: "fp8" }[val("precision", "auto")] || "Automatic", [
        field("Precision", c.select.md({ label: "Precision", value: val("precision", "auto"), disabled: free(engineSet), options: [{ value: "auto", label: "Automatic" }, { value: "bf16", label: "bf16 (fastest, double memory)" }, { value: "fp8", label: "fp8 (smallest)" }] , onChange: (x) => set("precision", x) }), "How a single fp8 model file is run. Automatic widens it to bf16 once when the graphics card has room, which makes every word faster; on the processor it stays fp8. Applies the next time the model loads."),
        toggle("Reuse the unchanged start of a request", "The start of a request that did not change since the last one (the rules, the conversation) is not read again, only the new part is.", "prefix_cache", true, free(engineSet)),
        num("Guess ahead (words)", val("lookup_tokens", 0), 0, 64, 1, "lookup_tokens", "The model may guess up to this many words from the prompt itself and check them in one step. Only helps when a rewrite mostly repeats the prompt, and costs time otherwise: off by default (0).", free(engineSet)),
        toggle("Compile the writing step", "Safetensors models on a graphics card only. The first request after loading is slow while it compiles, later ones can be several times faster. Replaces the reuse of the unchanged start and the guessing ahead. A model that cannot do it answers the plain way.", "compile_decode", false, free(engineSet)),
      ]),
      group("main", "Main settings", val("scope", "whole") === "own" ? "Only my own text" : "The whole prompt", [
        field("Rewrites", c.select.md({ label: "Rewrites", value: val("scope", "whole"), disabled: off(), options: [{ value: "whole", label: "The whole prompt" }, { value: "own", label: "Only my own text" }], onChange: (x) => set("scope", x) }), "Only my own text keeps the global prefix and postfix exactly as written and rewrites what sits between them."),
        num("Max tokens", val("max_length", 0), 0, 4096, 8, "max_length", "The longest a rewrite or a Chat answer may be. 0 means no limit: the model stops by itself, or when the context window is full.", free(engineSet)),
        toggle("Ask me a question first (briefing)", "Before rewriting, the model reads everything it was given and may ask you one short question. A window opens with an input: Send adds your answer to the request, Cancel rewrites without it. A run waits up to 15 minutes for you. Adds one short model call per rewrite.", "briefing", false, off()),
        num("Self-check passes", val("refine_passes", 0), 0, 3, 1, "refine_passes", "How many times the model checks its own rewrite against the rules and improves it. Each pass is another model call, so a rewrite takes longer.", off()),
        toggle("Greedy (always the likeliest word)", "The same rewrite every time; the first four dials below are not used, the repeat penalties still are.", "greedy", false, free(engineSet)),
        ...DIALS.filter(([n]) => !/penalty$/.test(n)).map(([n, d, lo, hi, st, hint]) => num(DIAL_LABEL[n], val(n, d), lo, hi, st, n, hint, free(engineSet, !greedy), true)),
        num("Seed", val("seed", 0), 0, 2 ** 53, 1, "seed", "0 = a fresh rewrite every Generate; any other number repeats the same rewrite. Greedy does not use it.", free(engineSet, !greedy), true),
        ...DIALS.filter(([n]) => /penalty$/.test(n)).map(([n, d, lo, hi, st, hint]) => num(DIAL_LABEL[n], val(n, d), lo, hi, st, n, hint, free(engineSet))),
        c.toggle.default({ label: "Show live writing on this page", hint: "Off: the Enhance page stays still while the model writes, so nothing jumps under your hands. The Chat tab still streams, and Last rewrite below fills in when the run ends.", checked: liveOn(), disabled: off(), onChange: (x) => { try { localStorage.setItem("fp.enhance.live", x ? "1" : "0"); } catch { /* private window: lasts until reload */ } liveFlag = x; if (!x) writing = null; draw(); } }),
      ]),
      group("think", "Thinking", thinks.length ? thinks.join(", ").replace(/^./, (x) => x.toUpperCase()) : "Off", [
        toggle("Thinking", "Let a thinking model reason first on a plain rewrite, with no comments. Its reasoning eats the token budget.", "thinking", false, off()),
        toggle("Enable thinking on comments", "A rewrite that has comments to follow reasons first. Off: it answers straight away and saves time. Needs \"Send everything into chat\" (Conversation).", "thinking_comments", true, off(chat)),
        toggle("Enable thinking on chat messages", "Messages of the Chat tab are reasoned over first. Off: they answer straight away. Needs \"Send everything into chat\" (Conversation).", "thinking_chat", true, free(engineSet, chat)),
        toggle("Enable thinking in Helper", "The Helper reasons first before it acts. Off: it acts straight away, which is faster.", "thinking_helper", true, free(engineSet)),
        num("Thinking budget", val("thinking_budget", 0), 0, 16384, 64, "thinking_budget", "Most tokens a model may think before the app closes the thought and makes it answer. 0 means no limit; 512 to 1024 is short.", free(engineSet)),
      ]),
      group("pic", "Picture", !pic ? "Off" : cont && val("last_frame", false) ? "The scene's, and the last frame before it" : "The scene's references, else its frames", [
        toggle("Use the picture", "Sends the scene's pictures to the model along with the prompt: its reference pictures, or its First and Last frame when it has no references. A scene with both sends only the references; a model that makes pictures is shown all of them.", "use_image", true, off()),
        toggle("Pass the last frame of previous scene as enhancer input", "Shows the model the previous scene's last frame, after the scene's own pictures. Off: the model is not shown it. The first scene has none. Needs Continuity on.", "last_frame", false, off(pic, cont), true),
      ]),
      group("ref", "Reference", [some(count("shortcuts"), "shortcut"), some(count("lorebooks"), "file")].filter(Boolean).join(", ") || "None", [
        field("Shortcuts to show the model", c.textarea.md({ label: "Shortcuts to show the model", rows: 2, disabled: off(), value: val("shortcuts", ""), placeholder: "one shortcut name per line", onCommit: (x) => set("shortcuts", x) }), "Names from your shortcut library. All of them are sent with every prompt. An entry that is also in a file below is sent once."),
        field("Lorebook / shortcut files", c.textarea.md({ label: "Lorebook files", rows: 2, disabled: off(), value: val("lorebooks", ""), placeholder: "one path per line", onCommit: (x) => set("lorebooks", x) }), "SillyTavern lorebooks or FunUI shortcut files on this computer. Only the entries a prompt mentions are sent; a prompt that mentions none sends none."),
        toggle("Name shortcuts to the model", "Off: the model gets only the text of each shortcut or lore entry, never its name, so it cannot write one into the prompt.", "name_entries", true, off()),
      ]),
      group("sys", "System prompts", own ? `${own} of ${PROMPTS.length} changed` : "All built-in", [
        c.hint.default({ text: "In the order a request meets it. An empty field uses the built-in text shown in it. Any field can use the macros listed below. Fields that do not apply are greyed out." }),
        field("Style", c.select.md({ label: "Style", value: style, disabled: off(), options: styles.map((n) => ({ value: n, label: n === "dynamic" ? "Dynamic (more motion)" : "Default" })), onChange: (x) => set("style", x) }), "Which built-in rewrite instructions an empty Rewrite instructions field means. Dynamic asks for a concrete action beat, a change over time and secondary motion in every shot; for a model that makes pictures, for a subject caught mid-action. Editing a picture has one text for both."),
        ...PROMPTS.map(([n, label, hint, rows, dflt, dep]) => field(label, c.textarea.md({ label, rows, disabled: CHAT.includes(dep) ? free(engineSet, live[dep]) : off(dep ? live[dep] : true), value: val(n, ""), placeholder: dflt ? dflt() : defaults && defaults.prompts ? defaults.prompts[n] || "" : "(built-in text)", onCommit: (x) => set(n, x) }), hint)),
        c.collapsible.default({ label: "Macros", body: c.region.stack({ gap: "xs", children: [
          ...Object.entries((defaults && defaults.macros) || {}).map(([n, d]) => c.hint.default({ text: `[[${n}]]: ${d}` })),
          c.hint.default({ text: "Nothing to show yet gives \"(nothing yet: none was given so far)\". A name that is not in this list stays as written. Turns that were shortened are only in [[CONVERSATION_SUMMARY]]." })] }) }),
      ]),
      group("conv", "Conversation", chat ? "On" : "Off", [
        toggle("Send everything into chat", "Keeps one running conversation with the model: each request goes out with its earlier answers, your ratings and comments on them. Your earlier prompts are not sent again. Off: each request goes out alone, with nothing said before it. Reset in the Chat tab starts it over.", "to_chat", false, free()),
        toggle("Pass the rating", "Part of the conversation: adds the rating of this scene, or of the scene just before it, next to the rewrite it is about.", "pass_rating", false, off(chat), true),
        toggle("Comment button", "Shows a Comment button next to a scene's rating. A comment goes to the model with the next Generate, the same as in the Chat tab.", "comment_button", false, off(chat), true),
        c.toggle.default({ under: true, label: "Ask why when I dislike a render", hint: "Right after you rate a render Disliked, a window asks what was wrong. Your answer is a comment on the last rewrite, used by the next Generate.", checked: Boolean(app.project && app.project.pref("enhance_ask_dislike", false) === true), disabled: off(chat), onChange: (v) => { if (app.project) app.project.setPref("enhance_ask_dislike", v); } }),
        toggle("Let the model edit its own rules", "The model can read its system prompts and propose changes to them in the Chat tab. Each change is shown before/after and applies only if you allow it. Needs a model with tool calls (Gemma 4, Qwen 3 and most newer chat models).", "self_edit", false, free(chat, engineSet), true),
        toggle("Summarise long conversations", "When a request would nearly fill the model's context window, the conversation so far is summarised and the summary is sent instead of every turn.", "compact", true, free(engineSet)),
        num("Context window (tokens)", val("context_tokens", 0), 0, 1048576, 256, "context_tokens", "Summarising starts at 80% of this. 0 uses 32768, or the model's own size if smaller.", free(engineSet, sum), true),
      ]),
      group("help", "Helper", `Temperature ${val("helper_temperature", 0.3)}`, [
        num("Max tokens in Helper", val("helper_max_length", 0), 0, 16384, 8, "helper_max_length", "The most the Helper may write in one answer. 0 means no limit, which is the default; it has its own setting so the rewrite's limit does not cut it short.", free(engineSet)),
        num("Helper temperature", val("helper_temperature", 0.3), 0, 2, 0.05, "helper_temperature", "The temperature the Helper writes with, apart from the one above. Low (0.3) keeps its tool calls steady; higher makes it wander.", free(engineSet)),
      ]),
      group("last", "Last rewrite", writing && !writing.done ? "Writing now" : last ? String(last.status || "") : "Nothing yet", readout(on), true),
    ]);
  }
  draw();
  refreshEngine();
  ps.ensureLoaded().then(draw);
  refreshDownloads();
  const watch = () => Promise.resolve().then(() => app.api.enhancerLive()).then((r) => {
    const now = liveOn() && r && r.id && !r.done ? r : null;
    if (JSON.stringify(now) !== JSON.stringify(writing)) { const ended = writing && !now; writing = now; if (alive && !app.dom.typingIn(page.node)) { if (ended) app.api.enhancerRuns().then((x) => { last = ownRuns(x.runs, app.project && app.project.project).slice(-1)[0] || last; draw(); }).catch(() => draw()); else draw(); } }
  }).catch(() => {}).finally(() => { if (alive) { tick = setTimeout(watch, writing ? 600 : 2500); if (tick && tick.unref) tick.unref(); } });
  watch();
  app.api.enhancerEncoders().then((r) => { encoders = { files: r.files || [], families: [] }; draw(); }).catch(() => {});
  // Another project's pipeline, or an edit made elsewhere: redraw, but never under a field being typed in.
  const typing = () => app.dom.typingIn(page.node);
  own(ps.subscribe(() => { fetchDefaults(); if (!typing()) draw(); }));
  // the built-in texts are those of the model picked and of the selected scene: asked for again when either changes them
  let asked = "";
  const fetchDefaults = () => {
    const by = madeBy(app), key = by.join("|");
    if (key === asked) return;
    asked = key;
    app.api.enhancerDefaults(...by).then((d) => { if (alive && asked === key) { defaults = d; draw(); } }).catch(() => { asked = ""; });
  };
  fetchDefaults();
  if (app.on) own(app.on((what) => { fetchDefaults(); if (what === "open") fetchRuns(); }));      // another project has its own last rewrite      // another scene picked, a picture given to it
  const fetchRuns = () => app.api.enhancerRuns().then((r) => { last = ownRuns(r.runs, app.project && app.project.project).filter((x) => x.kind !== "chat").slice(-1)[0] || null; if (!typing()) draw(); }).catch(() => {});
  fetchRuns();
  // a run that ends while this tab is open shows its prompt here without reopening it
  let phase = null;
  if (app.generate && app.generate.subscribe) own(app.generate.subscribe((st) => {
    const was = phase; phase = st && st.phase;
    if (was && was !== phase && (phase === "done" || phase === "failed")) fetchRuns();
  }));
  return page;
}
