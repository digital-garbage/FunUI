import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { inPlace, noteLast } from "../place.js";

test("buttons keep their place among their neighbours when a note beside them comes and goes", () => {
  setupDom();
  try {
    const host = document.createElement("div"), b = (t) => { const n = document.createElement("button"); n.textContent = t; return n; };
    const put = inPlace(host), order = () => [...host.children].map((n) => n.textContent).join(" ");
    put(b("Go"), b("Stop"));
    host.append(b("Render"));
    put(b("Go"), b("Stop"), noteLast(b("busy")));
    assert.equal(order(), "Go Stop busy Render");
    assert.equal(host.children[2].style.order, "1", "drawn after every button");
    put(b("Go"), b("Stop"));
    assert.equal(order(), "Go Stop Render");
    const same = b("Go"); put(same, b("Stop")); put(same);
    assert.equal(order(), "Go Render");
  } finally { teardownDom(); }
});
