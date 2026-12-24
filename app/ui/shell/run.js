// A generation, from Generate to a picture on screen.
//
// The backend's queue is the one record of what runs, not a second one beside
// it: two things tracking what is running is two things that can disagree. The
// app sends a frozen request to /fun/api/run, hears about it on
// /fun/api/run/events, and holds only what it needs to draw -- a view of the
// backend's state, never a copy of it. Results arrive already kept on this
// computer, so showing them never waits on the network.
//
// Everything the outside world provides is injected: `fetch`, `connect`, the
// client id. A run can then be driven end to end in a test without a server,
// and the test exercises this file rather than a mock of it.

export const IDLE = "idle";
export const QUEUED = "queued";
export const RUNNING = "running";
export const DONE = "done";
export const FAILED = "failed";
export const CANCELLED = "cancelled";

/** The socket, which is a different question from what a run is doing. */
export const OFFLINE = "offline";     // not opened yet
export const LIVE = "live";
export const LOST = "lost";           // dropped, and trying again

/** How long to wait before the next attempt: 1s, 2s, 4s ... capped at 30. */
export const backoff = (attempt) => Math.min(30_000, 1000 * 2 ** Math.max(0, attempt));

/** Where a produced file is served from, on this computer. */
export function viewUrl(image, base = "") {
  const q = new URLSearchParams({
    filename: image.filename || "",
    subfolder: image.subfolder || "",
    type: image.type || "output",
  });
  return `${base}/view?${q}`;
}

export function createRun({
  fetch: doFetch = globalThis.fetch,
  connect,
  clientId,
  base = "",
} = {}) {
  const listeners = new Set();
  let state = {
    phase: IDLE, promptId: null, started: null, progress: null, images: [], audio: [],
    error: null, node: null,
    // A longer-and-longer copy of the video a streaming run is making ({filename, frames, total, n}): the same file name each time, so n tells it changed.
    live: null,
    // A question the prompt enhancer asks before it rewrites ({id, question}), while the run waits for the answer.
    briefing: null,
    // Whether this page can still hear the app's server at all. Part of the run state
    // rather than a second thing to subscribe to: one state object is what
    // stops two parts of the UI disagreeing about what is happening.
    connection: OFFLINE,
  };

  const emit = (next) => {
    state = { ...state, ...next };
    if (state.stopping && ![QUEUED, RUNNING].includes(state.phase)) state.stopping = false;
    for (const fn of listeners) {
      try { fn(state); } catch { /* one listener must not stop the others */ }
    }
    watch();
  };

  // The socket is the fast path, not the only one: a run whose finish arrived while the socket was down (a tunnel
  // blip, a reload) would otherwise sit at "Generating" forever. The run's own record is asked on
  // reconnect, on adopt, and every half minute while a run is going.
  let poll = null;
  function watch() {
    const going = state.promptId && (state.phase === QUEUED || state.phase === RUNNING);
    if (going && !poll) { poll = setInterval(reconcile, 30000); if (poll.unref) poll.unref(); }      // unref: never what keeps a process alive
    if (!going && poll) { clearInterval(poll); poll = null; }
  }
  async function reconcile() {
    const id = state.promptId;
    if (!id || !(state.phase === QUEUED || state.phase === RUNNING) || typeof doFetch !== "function") return;
    let entry;
    try { const res = await doFetch(`${base}/fun/api/run/${encodeURIComponent(id)}`); entry = res.ok ? await res.json() : null; } catch { return; }
    if (!entry || state.promptId !== id || !(state.phase === QUEUED || state.phase === RUNNING)) return;     // moved on
    apply(entry);
  }

  /** One run's record, as the backend last told it, onto what the page shows. */
  function apply(r) {
    const was = state.phase;
    show(r);
    // The end is on this page now, so no other page needs to look after this run.
    if (state.phase !== was && [DONE, FAILED, CANCELLED].includes(state.phase) && typeof doFetch === "function")
      Promise.resolve().then(() => doFetch(`${base}/fun/api/run/${encodeURIComponent(r.id || state.promptId)}/told`, { method: "POST", keepalive: true })).catch(() => {});
  }

  function show(r) {
    // A question a module asks while the run waits ({id, question}); gone once answered or when the run ends.
    const asked = r.state === "running" && r.briefing ? r.briefing : null;
    if (((state.briefing && state.briefing.id) || "") !== ((asked && asked.id) || "")) emit({ briefing: asked });
    if (r.state === "queued") emit({ phase: QUEUED });
    else if (r.state === "running") {
      const p = r.progress || {};
      const live = r.live || null;
      emit({ phase: RUNNING, error: null, started: r.started || null, node: p.stage || null, progress: p.total ? { value: p.done || 0, max: p.total } : null,
             ...(((state.live && state.live.n) || 0) !== ((live && live.n) || 0) ? { live } : {}) });
    } else if (r.state === "done") {
      if (!r.outputs) { emit({ phase: RUNNING, started: r.started || null, node: "transfer", progress: null }); return; }
      const o = r.outputs;
      emit({ images: [...(o.images || []), ...(o.video || [])], audio: o.audio || [], phase: DONE, error: null, progress: null, node: null, live: null });
    } else if (r.state === "failed") {
      const e = r.error || {}, o = r.outputs || {};       // a streamed run that failed late still brings the chunks it finished
      emit({ phase: FAILED, progress: null, node: null, live: null, images: o.video || [], audio: [],
             error: { node: e.stage || null, module: e.module || null, held: Boolean(e.held), message: e.message || "the run failed", traceback: e.traceback || null } });
    } else if (r.state === "cancelled") {
      emit({ phase: CANCELLED, progress: null, node: null, live: null });
    }
  }

  // Only messages about OUR run are acted on. Every page hears every run, so a
  // second tab generating would otherwise drive this one's progress bar and,
  // worse, mark this run finished when it was somebody else's that ended.
  //
  // Strict about the id being KNOWN, which it is not for the length of the
  // request's round trip. Treating "no id yet" as "everything is mine" adopted a
  // stranger's result during that window -- this run went to Done, showing
  // somebody else's picture, before it had started.
  const mine = (data) => Boolean(state.promptId) && Boolean(data)
    && data.id === state.promptId;

  // Messages that arrived before the id did. Ours cannot be told apart from
  // anyone else's yet, so they are kept and sorted out once the id is known --
  // dropping them would lose a run that finished inside the round trip.
  // Bounded, because on a busy shared server this fills with other people's
  // traffic and nothing here needs the older end of it.
  const PENDING = 200;
  let pending = [];

  function settle(promptId) {
    emit({ promptId });
    const held = pending;
    pending = [];
    for (const message of held) handle(message);
    // A cancel asked for while the id was unknown could not be sent: there was
    // nothing to name. Now that the run has a name, it can be stopped by it.
    if (cancelWanted) sendCancel();
  }

  function handle(message) {
    const { type, data } = message || {};
    if (!type) return;

    // Not yet named: hold it rather than guess whose it is.
    //
    // Whenever the id is unknown, not only while queueing. A page that reloads
    // during a generation opens its socket first and learns which run is its
    // own a moment later, and everything arriving in between was being dropped
    // -- including the whole finish of a run that ended inside that moment,
    // which then left the app at Ready with the result lost.
    if (!state.promptId) {
      pending.push(message);
      if (pending.length > PENDING) pending.shift();
      return;
    }

    if (type === "run" && mine(data)) apply(data);
  }

  // A cancel asked for before the run had a name.
  let cancelWanted = false;

  async function sendCancel(hard = false) {
    cancelWanted = false;
    const id = state.promptId;

    // Cancels a run that is going and drops one still waiting, and answers
    // {"cancelled": false} for one that has already finished.
    let response;
    try {
      response = await doFetch(`${base}/fun/api/run/${encodeURIComponent(id)}/cancel${hard ? "?hard=1" : ""}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
    } catch {
      return null;
    }
    if (response.ok) {
      // A run that was only waiting never starts, so nothing else would move the
      // UI off "Queued". A running one is left to the socket, which says when it
      // actually stopped rather than when it was asked to.
      const body = await response.json().catch(() => ({}));
      if (body && body.cancelled && state.phase === QUEUED) {
        emit({ phase: CANCELLED, progress: null, node: null });
      }
    }
    return response;
  }

  let socket = null;
  let attempt = 0;
  let waiting = null;

  // A CLOSED socket is still an object. "Already listening" therefore cannot be
  // "there is a socket": every drop -- a laptop sleeping, a tunnel to a rented
  // box hiccuping, the backend restarting -- was permanent for that tab, and
  // silent. Progress and results simply stopped arriving while the GPU carried
  // on, and only a manual reload brought them back.
  //
  // readyState is undefined on a stand-in socket, and a stand-in is a live one.
  const alive = (s) => Boolean(s) && (s.readyState === undefined || s.readyState <= 1);

  function listen() {
    if (typeof connect !== "function") return null;
    if (alive(socket)) return socket;

    if (waiting) { clearTimeout(waiting); waiting = null; }
    socket = connect(clientId);
    if (!socket) return null;

    socket.addEventListener("open", () => { attempt = 0; emit({ connection: LIVE }); reconcile(); });
    socket.addEventListener("message", (event) => {
      // Binary frames are previews, which nothing here consumes yet. A parse
      // failure must not take the socket down with it.
      if (typeof event.data !== "string") return;
      try { handle(JSON.parse(event.data)); } catch { /* not for us */ }
    });

    // close AND error: a refused connection fires error without ever closing on
    // some browsers, and a dropped one closes without an error on others.
    const dropped = (which) => () => {
      if (which !== socket) return;              // an older socket letting go
      emit({ connection: LOST });
      retry();
    };
    socket.addEventListener("close", dropped(socket));
    socket.addEventListener("error", dropped(socket));
    return socket;
  }

  function retry() {
    if (waiting) return;
    const wait = backoff(attempt);
    attempt += 1;
    waiting = setTimeout(() => { waiting = null; listen(); }, wait);
    // Not a reason to keep a process alive: under a test runner a pending timer
    // is the difference between a suite that finishes and one that hangs.
    if (waiting && typeof waiting.unref === "function") waiting.unref();
  }

  return {
    get state() { return { ...state }; },

    /** Prompt ids seen on the socket while this page had no run of its own.
     *  Whoever is reattaching can ask which of them belongs here. */
    seen: () => [...new Set(pending.map((m) => m && m.data && m.data.id)
      .filter(Boolean))],
    subscribe(fn) {
      listeners.add(fn);
      // Guarded like every later delivery. Handing a subscriber the current
      // state is a delivery too, and doing it bare meant one bad listener took
      // down whoever was wiring the UI up -- at startup, before anything is on
      // screen to say so.
      try { fn(state); } catch { /* the same rule as emit */ }
      return () => listeners.delete(fn);
    },
    handle,                                       // for tests and for a socket owned elsewhere
    listen,
    /** Stop trying. Only a page being torn down wants this. */
    stopListening() {
      if (waiting) { clearTimeout(waiting); waiting = null; }
      if (socket && typeof socket.close === "function") socket.close();
      socket = null;
    },

    /**
     * Queue a prompt. Resolves with the prompt id, or throws with the reason.
     *
     * `extra`, when given, rides in `extra_data` alongside `client_id` --
     * the app's server keeps it with the run and gives it back on its queue, which is
     * the only way a reload can learn what a run in flight belongs to.
     */
    async start(prompt, { extra } = {}) {
      listen();
      pending = [];
      cancelWanted = false;
      emit({ stopping: false, phase: QUEUED, promptId: null, started: null, progress: null, images: [], audio: [], live: null,
             error: null, node: null });

      let response;
      try {
        response = await doFetch(`${base}/fun/api/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(extra ? { manifest: prompt, client_id: clientId, extra }
                                     : { manifest: prompt, client_id: clientId }),
        });
      } catch (err) {
        // The app's own server could not be reached at all.
        emit({ phase: FAILED, error: { message: `the queue could not be reached: ${err.message}` } });
        throw err;
      }

      const body = await response.json().catch(() => ({}));
      if (!response.ok) {
        // The backend refuses a bad request here, BEFORE anything loads a
        // model, and says why. That is the message worth showing.
        const detail = typeof body.error === "string" ? body.error : body.error && (body.error.message || body.error.type);
        emit({ phase: FAILED, error: {
          message: detail || `the backend refused this run (${response.status})`,
        } });
        throw new Error(detail || `queue refused: ${response.status}`);
      }

      settle(body.id || null);
      return body.id;
    },

    /** Ask for the run to stop. */
    async cancel(hard = false) {
      if (state.phase !== QUEUED && state.phase !== RUNNING) return false;
      emit({ stopping: true });                 // asked for: said until the run has ended
      if (!state.promptId) {
        // Nothing to name yet. Remembered and sent once the run has its id.
        cancelWanted = true;
        return true;
      }
      const sent = await sendCancel(hard);
      if (!sent || !sent.ok) { emit({ stopping: false }); return false; }      // it goes on: nobody heard
      // Not marked cancelled here: the server says when it actually stopped,
      // and claiming it early is how a UI ends up showing "cancelled" over a
      // run that is still burning GPU time.
      return true;
    },

    /**
     * Take over a run already in flight -- after a reload, the generation the
     * previous page load queued. The id comes from the backend's own queue, so this
     * adopts a real run rather than assuming one.
     */
    adopt(promptId, { running = true } = {}) {
      if (!promptId) return false;
      listen();
      // A job waiting its turn is queued, not running. Saying "working" over a
      // run that has not started is the same small lie as saying "cancelled"
      // over one that has not stopped.
      emit({ stopping: false, phase: running ? RUNNING : QUEUED, started: null, images: [], audio: [], live: null,
             error: null, node: null });
      settle(promptId);
      reconcile();                              // a run that finished before this page heard of it
      return true;
    },

    images: () => state.images.map((image) => viewUrl(image, base)),
    reset() {
      pending = [];
      cancelWanted = false;
      emit({ phase: IDLE, promptId: null, started: null, progress: null, images: [],
             audio: [], error: null, node: null, live: null });
    },
  };
}
