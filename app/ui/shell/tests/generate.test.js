import test from "node:test";
import assert from "node:assert/strict";
import { createGenerate } from "../generate.js";

test("a page that was loaded again follows its own run before one whose page was closed", async () => {
  const kept = { fetch: globalThis.fetch, window: globalThis.window, WebSocket: globalThis.WebSocket }, asked = [];
  const item = (id, scene) => ({ id, client: "me", state: "running", extra: { funui_scene_id: scene, funui_project_id: "P" } });
  const running = [item("own", "a")];
  globalThis.window = { sessionStorage: { getItem: () => "me", setItem() {} }, location: { protocol: "http:", host: "x" }, WebSocket: class { addEventListener() {} } };
  globalThis.WebSocket = globalThis.window.WebSocket;
  globalThis.fetch = async (url) => {
    asked.push(url);
    const body = url.endsWith("/queue") ? { running, pending: [] } : url.endsWith("/left") ? item("others", "b") : item("own", "a");
    return { ok: true, json: async () => body };
  };
  try {
    for (const want of ["own", "others"]) {
      const g = createGenerate({ pipeline: { slots: () => [] } });
      await g.ready;
      assert.equal(g.run.state.promptId, want);
      g.run.reset(); g.run.stopListening();
      running.length = 0;                            // the second time it has none of its own
    }
  } finally { Object.assign(globalThis, kept); }
});
