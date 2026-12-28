import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => teardownDom());

/** Clicks a row of the open menu; a row of its "Use as" part after opening that. */
const rowOf = (label) => [...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent === label);
const useAs = (label) => { rowOf("Use as").click(); const row = rowOf(label); assert.ok(row, label); return row; };

test("a click on a tile looks at it on the monitor; the context menu's resolution-source entry sets the scene's source, audio refused", async () => {
  const set = [], said = [];
  const project = { selected: { id: "s1" }, setScene: (...a) => set.push(a) };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "a.wav", kind: "audio" }] }) };
  const host = document.createElement("div");
  const app = { project, api, mediaPeek: {}, say: (w) => said.push(w), on: () => () => {} };
  hub.setup({ host, app });
  await new Promise((r) => setTimeout(r, 10));
  const cells = [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")];
  assert.equal(cells.length, 2);
  const named = (n) => cells.find((x) => x.textContent.includes(n));
  named("cat.png").click();
  assert.deepEqual([app.mediaPeek.item.id, said.filter((w) => w === "media.peek")], ["m1", ["media.peek"]]);
  assert.deepEqual(set, []);                                // looking changes nothing
  named("a.wav").click();
  assert.equal(app.mediaPeek.item.id, "m2");
  named("cat.png").dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
  useAs("Aspect ratio source (selected scene)").click();
  assert.deepEqual(set, [["s1", "source_image", "m1"]]);
  named("a.wav").dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
  const refused = useAs("Aspect ratio source (selected scene)");
  assert.deepEqual([refused.disabled, refused.title], [true, "A sound has no shape."]);
  document.querySelectorAll(".cx-popover").forEach((n) => n.remove());
});


test("the selected scene's references are marked on their tiles, and the menu takes one back off", async () => {
  const set = [];
  const doc = { fixed_references: { m3: 3 }, scenes: [{ id: "s1", references: ["m2", "m1"] }, { id: "s2", references: ["m1"] }] };
  const project = { selected: doc.scenes[0], project: doc, setScene: (...a) => set.push(a), edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }, { id: "m3", name: "owl.png", kind: "image" }] }) };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const named = (n) => [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(n));
  const flag = (n) => [...named(n).querySelectorAll(".cx-cell-flag")].map((x) => x.textContent).join();
  assert.deepEqual([flag("dog.png"), flag("cat.png"), flag("owl.png")], ["R1", "R2", "R3 •"]);
  const clear = [...host.querySelectorAll("button")].find((b) => (b.title || "").startsWith("Clear references"));
  assert.ok(clear && !clear.hidden && /2 in use/.test(clear.title), "counts every picture in any scene's own list; pins are not counted");
  document.querySelectorAll(".cx-popover").forEach((n) => n.remove());
  named("dog.png").dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
  const stop = useAs("Reference (selected scene)");
  assert.deepEqual([stop.disabled, stop.getAttribute("aria-checked")], [false, "true"], "checked, and a second click takes it off");
  stop.click();
  assert.deepEqual(set, [["s1", "references", ["m1"]]]);
  clear.click();
  assert.deepEqual([doc.scenes.map((x) => x.references), doc.fixed_references], [[[], []], { m3: 3 }], "one click empties every scene's list; the pin stays");
});

test("a changed pin repaints the slot numbers on the tiles even when the list of references is the same", async () => {
  const fixed = { m1: 2 };
  const project = { selected: { id: "s1", references: ["m1", "m2"] }, project: { fixed_references: fixed }, setScene: () => {} };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }] }) };
  const host = document.createElement("div");
  let fire;
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: (cb) => { fire = cb; return () => {}; } } });
  await new Promise((r) => setTimeout(r, 10));
  const flag = (n) => [...[...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(n)).querySelectorAll(".cx-cell-flag")].map((x) => x.textContent).join();
  assert.deepEqual([flag("cat.png"), flag("dog.png")], ["R2 •", "R1"], "pinned at 2 (marked with a pin), the other takes the free number");
  delete fixed.m1;
  fire("project");
  assert.deepEqual([flag("cat.png"), flag("dog.png")], ["R1", "R2"], "unpinned: back to list order");
});

test("a reference's tile menu pins it at the slot number it holds, for every scene, and takes the pin off again", async () => {
  const doc = { fixed_references: {} };
  const project = { selected: { id: "s1", references: ["m1", "m2"] }, project: doc, setScene: () => {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }, { id: "m3", name: "owl.png", kind: "image" }] }) };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const named = (n) => [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(n));
  const menuFor = (n) => {
    document.querySelectorAll(".cx-popover").forEach((x) => x.remove());
    named(n).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    return [...document.querySelectorAll(".cx-menu-item")].map((b) => b.textContent);
  };
  assert.ok(menuFor("dog.png").includes("Pin this reference to slot R2"));
  assert.ok(!menuFor("owl.png").some((t) => t.includes("slot R")), "a picture that is no reference has nothing to pin");
  menuFor("dog.png");
  assert.equal(rowOf("Pin this reference to slot R2").getAttribute("aria-checked"), "false");
  rowOf("Pin this reference to slot R2").click();
  assert.deepEqual(doc.fixed_references, { m2: 2 });
  menuFor("dog.png");
  assert.equal(rowOf("Pin this reference to slot R2").getAttribute("aria-checked"), "true");
  rowOf("Pin this reference to slot R2").click();
  assert.deepEqual(doc.fixed_references, {});
});

test("toggling a reference leaves the other tiles untouched, so the bin does not jump or reload its thumbnails", async () => {
  const scene = { id: "s1", references: [] };
  const project = { selected: scene, project: { fixed_references: {} }, setScene: () => {} };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }, { id: "m3", name: "owl.png", kind: "image" }] }) };
  const host = document.createElement("div");
  let fire;
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: (cb) => { fire = cb; return () => {}; } } });
  await new Promise((r) => setTimeout(r, 10));
  const tiles = () => [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")];
  const before = tiles();
  scene.references = ["m2"];
  fire("change");
  const after = tiles();
  assert.equal(after.length, 3);
  assert.equal(after[0], before[0], "cat.png: same tile");
  assert.equal(after[2], before[2], "owl.png: same tile");
  assert.notEqual(after[1], before[1], "dog.png is the one that changed: it gained its R1 mark");
  assert.equal(after[1].querySelector(".cx-cell-flag").textContent, "R1");
});

test("redrawing the bin keeps keyboard focus on the tile that has it", async () => {
  const project = { selected: { id: "s1", references: [] }, project: {}, setScene: () => {} };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }] }) };
  const host = document.createElement("div");
  document.body.append(host);
  let fire;
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: (cb) => { fire = cb; return () => {}; } } });
  await new Promise((r) => setTimeout(r, 10));
  const tile = [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("dog.png"));
  tile.focus(); const was = document.activeElement === tile;
  project.selected.references = ["m1"];
  fire("project");
  const now = [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("dog.png")); assert.ok(was, "focusable"); assert.equal(now, tile, "same tile node"); assert.equal(document.activeElement, tile, "the focused tile survives the redraw");
  host.remove();
});

test("pinning the first reference repaints its tile even though no number moves; toggling the focused tile keeps its focus", async () => {
  const fixed = {};
  const project = { selected: { id: "s1", references: ["m1", "m2"] }, project: { fixed_references: fixed }, setScene: () => {} };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }] }) };
  const host = document.createElement("div");
  document.body.append(host);
  let fire;
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: (cb) => { fire = cb; return () => {}; } } });
  await new Promise((r) => setTimeout(r, 10));
  const cell = (n) => [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(n));
  fixed.m1 = 1;
  fire("project");
  assert.match(cell("cat.png").textContent, /R1 •/, "pinned: the pin shows");
  cell("dog.png").focus();
  project.selected.references = ["m1"];
  fire("project");
  assert.equal(document.activeElement, cell("dog.png"), "the focused tile, rebuilt, keeps the focus");
  host.remove();
});

// Sort, view and tile size live in a pop-up behind the gear button: open it and hand back what is inside.
const looks = async (host) => {
  [...host.querySelectorAll("button")].find((b) => b.title === "Sort and view").click();
  await new Promise((r) => setTimeout(r, 0));
  return [...document.querySelectorAll(".cx-popover")].pop();
};

test("the bin's view and sort are kept with the project and come back on the next start", async () => {
  const store = {};
  const project = { project: { id: "p1" }, selected: null, pref: (k, d) => (k in store ? store[k] : d), setPref: (k, v) => { store[k] = v; } };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }] }) };
  const mount = async () => {
    const host = document.createElement("div");
    hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
    await new Promise((r) => setTimeout(r, 10));
    return host;
  };
  let host = await mount();
  let pop = await looks(host);
  const sel = pop.querySelector("select");
  sel.value = "added"; sel.dispatchEvent(new window.Event("change", { bubbles: true }));
  [...pop.querySelectorAll("button")].find((b) => b.textContent.trim() === "List").click();
  assert.deepEqual(store.media_show, { sort: "added", sortExports: "added", view: "list", cols: "0" });
  host = await mount();
  assert.equal((await looks(host)).querySelector("select").value, "added");
  store.media_show = { sort: "bogus", view: "list", cols: "9" };
  host = await mount();
  assert.equal((await looks(host)).querySelector("select").value, "name", "an unknown saved choice falls back");
});

test("a video can be the aspect ratio source from the menu too, as on the Scene tab", async () => {
  const set = [], host = document.createElement("div");
  const api = { media: async () => ({ media: [{ id: "v1", name: "walk.mp4", kind: "video" }] }) };
  hub.setup({ host, app: { project: { selected: { id: "s1" }, setScene: (...a) => set.push(a) }, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const open = () => host.querySelector(".cx-cell:not(.cx-cell-add)").dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
  open();
  assert.equal(useAs("First frame (selected scene)").title, "Only a picture can be used as this.");
  document.querySelectorAll(".cx-popover").forEach((n) => n.remove());
  open();
  useAs("Aspect ratio source (selected scene)").click();
  assert.deepEqual(set, [["s1", "source_image", "v1"]]);
});

test("a project that opens after the bin still gets its saved view and sort", async () => {
  const store = { media_show: { sort: "added", view: "list", cols: "2" } };
  const project = { project: null, selected: null, pref: (k, d) => (project.project && k in store ? store[k] : d), setPref: (k, v) => { store[k] = v; } };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }] }) };
  let fire;
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: (cb) => { fire = cb; return () => {}; } } });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal((await looks(host)).querySelector("select").value, "name");
  project.project = { id: "p1" };                        // the project arrives
  fire();
  const pop = document.querySelectorAll(".cx-popover"), open = pop[pop.length - 1];           // still open from above: the same controls
  assert.equal(open.querySelector("select").value, "added");
  assert.equal([...open.querySelectorAll(".cx-segment.cx-on")].map((b) => b.textContent).join(), "List,2×");
  assert.equal([...host.querySelectorAll(".cx-segment.cx-on")].map((b) => b.textContent).join(), "Media,All");
});

function menuTest(name, mediaList, doc, label, check) {
  test(name, async () => {
    const project = { selected: doc.scenes[0], project: doc, setScene: () => {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
    const api = { media: async () => ({ media: mediaList }) };
    const host = document.createElement("div");
    hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
    await new Promise((r) => setTimeout(r, 10));
    document.querySelectorAll(".cx-popover, .cx-toast").forEach((n) => n.remove());
    [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("cat.png")).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    useAs(label).click();
    await check(doc);
  });
}
const cat = [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "a.wav", kind: "audio" }];

menuTest("the aspect ratio source for all scenes sets every scene and is remembered for new ones", cat,
  { scenes: [{ id: "s1", source_image: "" }, { id: "s2", source_image: "m9" }, { id: "s3", source_image: "m1" }] },
  "Aspect ratio source (all scenes)", async (d) => {
    assert.deepEqual(d.scenes.map((s) => s.source_image), ["m1", "m1", "m1"]);
    assert.equal(d.fixed_source_image, "m1");
    const { addScene } = await import("../../shell/edits.js");
    assert.equal(addScene(d).source_image, "m1");
  });

menuTest("a second click takes it off every scene that has it and off the ones still to come", cat,
  { fixed_source_image: "m1", scenes: [{ id: "s1", source_image: "m1" }, { id: "s2", source_image: "m9" }] },
  "Aspect ratio source (all scenes)", async (d) => {
    assert.equal(d.fixed_source_image, null);
    assert.deepEqual(d.scenes.map((s) => s.source_image), ["", "m9"], "another picture stays");
    const { addScene } = await import("../../shell/edits.js");
    assert.equal(addScene(d).source_image, undefined);
  });

menuTest("reference for all scenes skips scenes that have it or are full, pinned counts as having it", cat,
  { fixed_references: { z: 1 }, scenes: [{ id: "s1" }, { id: "s2", references: ["m1"] }, { id: "s3", references: Array.from({ length: 15 }, (_, i) => `r${i}`) }, { id: "s4", references: ["a"] }] },
  "Reference (all scenes)", async (d) => {
    assert.deepEqual(d.scenes.map((s) => s.references), [["m1"], ["m1"], Array.from({ length: 15 }, (_, i) => `r${i}`), ["a", "m1"]]);
    const { addScene } = await import("../../shell/edits.js");
    assert.deepEqual(addScene(d).references, ["m1"], "a new scene gets it too");
  });

menuTest("a reference taken off all scenes leaves the other references alone", cat,
  { every_references: ["m1", "b"], scenes: [{ id: "s1", references: ["a", "m1"] }, { id: "s2" }] },
  "Reference (all scenes)", (d) => assert.deepEqual([d.scenes.map((s) => s.references), d.every_references], [[["a"], undefined], ["b"]]));

for (const [key, label] of [["first_frame", "First frame"], ["last_frame", "Last frame"]]) {
  test(`${label}: greyed with the reason while the model takes none, else set for one scene or for all`, async () => {
    const doc = { scenes: [{ id: "s1" }, { id: "s2", [key]: "m9" }] }, set = [];
    let slots = [];
    const project = { selected: doc.scenes[0], project: doc, setScene: (...a) => set.push(a), edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
    const host = document.createElement("div");
    hub.setup({ host, app: { project, api: { media: async () => ({ media: cat }) }, pipeline: { slots: () => slots }, mediaPeek: {}, say: () => {}, on: () => () => {} } });
    await new Promise((r) => setTimeout(r, 10));
    const menu = () => { document.querySelectorAll(".cx-popover, .cx-toast").forEach((n) => n.remove()); [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("cat.png")).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true })); };
    menu();
    assert.match(useAs(`${label} (all scenes)`).title, /current model takes no/);
    assert.equal(rowOf(`${label} (all scenes)`).disabled, true);
    slots = [{ roles: [{ at: `assets.${key}` }] }];
    menu(); useAs(`${label} (selected scene)`).click();
    assert.deepEqual(set, [["s1", key, "m1"]]);
    menu(); useAs(`${label} (all scenes)`).click();
    assert.deepEqual([doc.scenes.map((s) => s[key]), doc[`fixed_${key}`]], [["m1", "m1"], "m1"]);
    slots = [];
    menu();
    assert.equal(useAs(`${label} (all scenes)`).disabled, false, "what is on can be taken off under any model");
    rowOf(`${label} (all scenes)`).click();
    assert.deepEqual([doc.scenes.map((s) => s[key]), doc[`fixed_${key}`]], [[null, "m9"], null], "the second scene has its own back");
  });
}

test("Guide frame: added in the middle of the clip from a picture's menu, and taken off again", async () => {
  const doc = { num_frames_per_scene: 121, frame_rate: 24, scenes: [{ id: "s1" }] };
  let slots = [];
  const project = { selected: doc.scenes[0], project: doc, setScene: (_id, key, v) => { doc.scenes[0][key] = v; }, edit: (fn) => fn(doc) };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api: { media: async () => ({ media: cat }) }, pipeline: { slots: () => slots }, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const menu = () => { document.querySelectorAll(".cx-popover, .cx-toast").forEach((n) => n.remove()); [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("cat.png")).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true })); };
  menu();
  assert.match(useAs("Guide frame (selected scene)").title, /current model takes no/);
  slots = [{ roles: [{ at: "assets.guide_1" }] }];
  menu(); useAs("Guide frame (selected scene)").click();
  assert.deepEqual(doc.scenes[0].guide_frames, [{ media: "m1", at: 2.5, strength: 1 }]);
  slots = [];
  menu(); useAs("Guide frame (selected scene)").click();
  assert.deepEqual(doc.scenes[0].guide_frames, []);
});

test("Delete after picking files ends Select mode, and the bin's controls are pinned at the top", async () => {
  const project = { selected: null, project: { fixed_references: {} }, setScene: () => {}, edit: () => {} };
  let list = [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }];
  const api = { media: async () => ({ media: list }), deleteMedia: async (id) => { list = list.filter((m) => m.id !== id); } };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const btn = (t) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith(t) || (b.title || "").startsWith(t));
  assert.ok(host.querySelector(".cx-stack-sticky button"), "the controls sit in the pinned stack");
  document.body.append(host);
  btn("Select").click();
  host.querySelector(".cx-cell:not(.cx-cell-add)").click();
  assert.equal(btn("Delete the picked").textContent, "1");
  btn("Delete the picked").click();
  await new Promise((r) => setTimeout(r, 10));
  [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Delete").pop().click();
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(host.querySelectorAll(".cx-cell:not(.cx-cell-add)").length, 1);
  assert.ok(btn("Select"), "back to Select, not Done");
  assert.ok(btn("Delete the picked").closest("[hidden]"));
  host.remove();
});

test("deleting a pinned picture from the bin clears its pin, its aspect ratio pin and the scene references", async () => {
  const doc = { fixed_source_image: "m2", fixed_references: { m2: 2, m1: 1 }, scenes: [{ id: "s1", source_image: "m2", references: ["m1", "m2"] }, { id: "s2", references: ["m2"] }] };
  const project = { selected: doc.scenes[0], project: doc, setScene: () => {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
  let list = [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "dog.png", kind: "image" }];
  const api = { media: async () => ({ media: list }), deleteMedia: async (id) => { list = list.filter((m) => m.id !== id); } };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  document.body.append(host);
  const btn = (t) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith(t) || (b.title || "").startsWith(t));
  btn("Select").click();
  [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("dog.png")).click();
  assert.equal(btn("Delete the picked").textContent, "1");
  btn("Delete the picked").click();
  await new Promise((r) => setTimeout(r, 10));
  [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Delete").pop().click();
  await new Promise((r) => setTimeout(r, 30));
  assert.deepEqual(doc.fixed_references, { m1: 1 });
  assert.equal(doc.fixed_source_image, null);
  assert.deepEqual(doc.scenes.map((x) => [x.source_image, x.references]), [["", ["m1"]], [undefined, []]]);
  host.remove();
});

test("references are numbered per kind: the first sound is R1 even when a picture holds the first slot", async () => {
  const doc = { scenes: [{ id: "s1", references: ["m1", "m2", "m3"] }] };
  const project = { selected: doc.scenes[0], project: doc, setScene() {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "song.wav", kind: "audio" }, { id: "m3", name: "dog.png", kind: "image" }] }) };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const flag = (n) => [...[...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(n)).querySelectorAll(".cx-cell-flag")].map((x) => x.textContent).join();
  assert.deepEqual([flag("cat.png"), flag("song.wav"), flag("dog.png")], ["R1", "R1", "R2"]);
});

test("the pin menu of a sound says the number its tile shows (R1) and pins the slot it holds (2)", async () => {
  const doc = { fixed_references: {} };
  const project = { selected: { id: "s1", references: ["m1", "m2"] }, project: doc, setScene: () => {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }, { id: "m2", name: "song.wav", kind: "audio" }] }) };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  document.querySelectorAll(".cx-popover").forEach((x) => x.remove());
  [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("song.wav")).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
  const item = [...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes("slot R"));
  assert.equal(item.textContent, "Pin this reference to slot R1");
  item.click();
  assert.deepEqual(doc.fixed_references, { m2: 2 });
});

test("the first tile of the bin is a pinned plus tile that opens the file chooser, and is not a file", async () => {
  const project = { selected: null, project: { id: "p1" }, setScene: () => {} };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.png", kind: "image" }] }) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const first = host.querySelector(".cx-cell");
  assert.ok(first.classList.contains("cx-cell-add"), "pinned first, like a picture");
  assert.match(first.textContent, /Add files/);
  assert.equal(first.draggable, false);
  let opened = 0;
  host.querySelector('input[type="file"]').addEventListener("click", (e) => { e.preventDefault(); opened += 1; });
  first.click();
  assert.equal(opened, 1, "a click asks for files");
  host.remove();
});

test("deleting a file the timeline plays from says so before it is gone", async () => {
  const doc = { fixed_references: {}, scenes: [{ id: "s1", references: [] }], video_clips: [{ id: "v1", media_ref: "m1", start_sec: 0, dur_sec: 2, in_sec: 0 }],
    audio_tracks: [{ media_ref: "m3" }, { pinned_bin_ref: "m3" }], overlay_tracks: [{ media_ref: "m4" }] };
  const project = { selected: doc.scenes[0], project: doc, setScene: () => {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) };
  const api = { media: async () => ({ media: [{ id: "m1", name: "cat.mp4", kind: "video" }, { id: "m2", name: "dog.png", kind: "image" }, { id: "m3", name: "rain.wav", kind: "audio" }, { id: "m4", name: "logo.png", kind: "image" }] }) };
  const host = document.createElement("div");
  hub.setup({ host, app: { project, api, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  for (const [name, words] of [["cat.mp4", "One video on this project's timeline plays from it: Render stops there until you remove or replace it."], ["dog.png", ""],
    ["rain.wav", "2 sounds or pictures on this project's timeline play from it: Render leaves them out and says so."], ["logo.png", "One sound or picture on this project's timeline plays from it: Render leaves it out and says so."]]) {
    document.querySelectorAll(".cx-popover").forEach((n) => n.remove());
    [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes(name))
      .dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    [...document.querySelectorAll(".cx-menu-item")].find((b) => b.textContent.includes("Delete from the bin")).click();
    await new Promise((r) => setTimeout(r, 10));
    const box = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"]')].pop();
    assert.equal((box.textContent.match(/(One|\d+) [a-z ]+ on this project's timeline.*?\.(?= |$|Cancel|Delete)/) || [""])[0], words);
    [...box.querySelectorAll("button")].find((b) => b.textContent.trim() === "Cancel").click();
  }
});

test("a reference is greyed with the reason while the model takes none, and one that is set can still be taken off", async () => {
  const doc = { scenes: [{ id: "s1" }] }, slots = [{ id: "size", roles: [{ at: "project.video", input: "width" }] }];
  const project = { selected: doc.scenes[0], project: doc, setScene: () => {}, edit: (fn) => fn(doc), addMade: (fn) => fn(doc) }, host = document.createElement("div");
  hub.setup({ host, app: { project, api: { media: async () => ({ media: cat }) }, pipeline: { slots: () => slots }, mediaPeek: {}, say: () => {}, on: () => () => {} } });
  await new Promise((r) => setTimeout(r, 10));
  const look = (label) => {
    document.querySelectorAll(".cx-popover, .cx-toast").forEach((n) => n.remove());
    [...host.querySelectorAll(".cx-cell:not(.cx-cell-add)")].find((x) => x.textContent.includes("cat.png")).dispatchEvent(new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    const row = useAs(label);
    return [row.disabled || row.getAttribute("aria-disabled") === "true", row.title];
  };
  for (const label of ["Reference (selected scene)", "Reference (all scenes)"]) assert.deepEqual(look(label), [true, "The current model takes no references."]);
  doc.scenes[0].references = ["m1"];
  doc.every_references = ["m1"];
  for (const label of ["Reference (selected scene)", "Reference (all scenes)"]) assert.equal(look(label)[0], false, label);
  Object.assign(doc, { scenes: [{ id: "s1" }], every_references: [] });
  project.selected = doc.scenes[0];
  slots.push({ id: "ref", roles: [{ at: "assets.reference_1", input: "media_id" }] });
  assert.equal(look("Reference (all scenes)")[0], false);
});
