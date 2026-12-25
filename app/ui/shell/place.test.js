import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../composer/tests/_dom.js";
import { inPlace } from "./place.js";

test.before(() => setupDom());
test.after(() => teardownDom());

test("a button that goes away for a while comes back where it was, so its neighbours keep their order", () => {
  const host = document.createElement("div"), b = (name) => Object.assign(document.createElement("button"), { textContent: name });
  const first = inPlace(host), second = inPlace(host);
  first(b("Upscale")); second(b("Rate"), b("Why"));
  const seen = () => [...host.children].map((n) => n.textContent).join(" ");
  assert.equal(seen(), "Upscale Rate Why");
  first(); second();
  assert.equal(seen(), "");
  second(b("Rate")); first(b("Upscale"));
  assert.equal(seen(), "Upscale Rate");
  first(b("Upscaling"));
  assert.equal(seen(), "Upscaling Rate");
});
