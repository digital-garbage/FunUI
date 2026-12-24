// This tab's identity to the backend, and its socket.
//
// The id is REMEMBERED, because the backend addresses progress and results to the
// client that queued the run: a reload with a new id hears nothing about the
// generation already in flight -- the run continues, the GPU time is spent, and
// the app sits there saying Ready.
//
// Remembered per TAB, not per browser: a run belongs to the tab that queued it,
// and two tabs with one id would both take it for theirs.
// sessionStorage is exactly the right lifetime: it survives a reload of this
// tab, which is what reattach needs, and does not reach another tab.
//
// The one gap: duplicating a tab copies its sessionStorage, so a duplicate
// starts out sharing the id. That is the same collision, from a deliberate act,
// and there is nothing readable on the page that would tell the two apart.

import { openSocket } from "./envelope.js";

const KEY = "funui.client-id";

let lone = null;
export function clientId() {
  try {
    const kept = window.sessionStorage.getItem(KEY);
    if (kept) return kept;
  } catch { /* private mode: a fresh id per load, which still works */ }

  if (lone) return lone;
  const fresh = (globalThis.crypto && globalThis.crypto.randomUUID)
    ? globalThis.crypto.randomUUID()
    : `funui-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  try { window.sessionStorage.setItem(KEY, fresh); } catch { lone = fresh; }          // nowhere to keep it: the same one for as long as this page lives
  return fresh;
}

/** The app server's run events, on whatever origin served this page. */
export function connect(id) {
  const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
  return openSocket(`${scheme}//${window.location.host}/fun/api/run/events?clientId=${encodeURIComponent(id)}`);
}

/** A run entry of the server, in the words the page reattaches with. */
const found = (item, running) => {
  const extra = item.extra || {};
  return { promptId: item.id, running, sceneId: extra.funui_scene_id || null,
           sceneIds: Array.isArray(extra.funui_scene_ids) ? extra.funui_scene_ids : [],
           projectId: extra.funui_project_id || null, ...(extra.funui_made ? { made: extra.funui_made } : {}) };
};

/** A run whose page was closed, going on or finished meanwhile: it is this page's from here on, so its result still reaches its clip. Or null. */
export async function leftFor(id, { fetch: doFetch = globalThis.fetch, base = "" } = {}) {
  try {
    const response = await doFetch(`${base}/fun/api/run/left`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ client: id }) });
    const item = response.ok ? await response.json() : null;
    return item && item.id ? found(item, item.state !== "queued") : null;
  } catch { return null; }
}

/**
 * What this browser already has in the queue: {promptId, running}, or null.
 *
 * Asked of the queue rather than remembered locally: a run this page queued
 * may have finished, been cancelled, or been dropped while the page was gone,
 * and a remembered id would reattach the UI to a run that no longer exists.
 *
 * BOTH halves, running and waiting: a reload while a run waits its turn must
 * find it too, or Generate comes back and the same job is queued twice.
 */
export async function queuedFor(id, { fetch: doFetch = globalThis.fetch, base = "" } = {}) {
  let response;
  try {
    response = await doFetch(`${base}/fun/api/run/queue`);
  } catch {
    return null;                                 // no queue reachable: nothing to reattach to
  }
  if (!response.ok) return null;

  const body = await response.json().catch(() => ({}));
  for (const [half, running] of [[body.running, true], [body.pending, false]]) {
    for (const item of half || []) {
      if (!item || item.client !== id || !item.id) continue;
      return found(item, running);
    }
  }
  return null;
}

/**
 * Which of these runs was this browser's, among ones that have already
 * finished.
 *
 * Only ids seen on this page's own socket are ever asked about, so nothing here
 * can resurrect a result from an hour ago: a run that ended while the page was
 * loading is the case this exists for, and it is indistinguishable from a lost
 * result without it.
 */
export async function finishedFor(id, candidates,
    { fetch: doFetch = globalThis.fetch, base = "", onFound } = {}) {
  for (const runId of [...(candidates || [])].reverse()) {
    let response;
    try {
      response = await doFetch(`${base}/fun/api/run/${encodeURIComponent(runId)}`);
    } catch {
      return null;                               // nothing reachable
    }
    if (!response.ok) continue;

    const run = await response.json().catch(() => ({}));
    if (run && run.client === id) {
      // `onFound` hands back what the run was queued with, without changing
      // what this function returns everywhere else it is called.
      if (onFound) onFound({ ...(run.extra || {}), client_id: id });
      return runId;
    }
  }
  return null;
}
