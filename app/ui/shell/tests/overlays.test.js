import test from "node:test";
import assert from "node:assert/strict";
import * as ov from "../overlays.js";

test("the first overlay makes its lane; later ones go on the top lane, or on a new one where its place is taken", () => {
  const p = { width: 1000 };
  const a = ov.addText(p, 2, { text: " Hi " }), b = ov.addImage(p, "m1", "pic", 5);
  assert.equal(p.overlay_lanes.length, 1);
  assert.deepEqual([a.text, a.start_sec, a.lane_id === b.lane_id, b.width_px], ["Hi", 2, true, 350]);
  const lane = ov.addLane(p);
  assert.equal(ov.addText(p, 0).lane_id, lane.id);
  const over = ov.addText(p, 2.5);          // the text at 0 lasts to 3
  assert.deepEqual([p.overlay_lanes.length, over.lane_id === p.overlay_lanes[2].id], [3, true], "one overlay never hides another");
  assert.equal(ov.addText(p, 9, {}, lane.id).lane_id, lane.id, "a lane that was asked for is kept");
});

const seen = (p) => p.overlay_lanes.map((l) => p.overlay_tracks.filter((o) => o.lane_id === l.id).map((o) => o.label));
const named = (p, at, name, laneId) => Object.assign(ov.addText(p, at, {}, laneId), { label: name });

test("an overlay that ends up on another one gets a lane above it, so both stay in sight", () => {
  const edits = { move: (p, b) => ov.move(p, b.id, -4), "trim in": (p, b) => ov.trim(p, b.id, "in", -3), window: (p, b) => ov.update(p, b.id, { start_sec: 1 }) };
  for (const [how, edit] of Object.entries(edits)) {
    const p = {}; named(p, 0, "a"); const b = named(p, 5, "b");
    edit(p, b);
    assert.deepEqual(seen(p), [["a"], ["b"]], how);
  }
  const p = {}, a = named(p, 0, "a"), b = named(p, 3, "b");
  assert.deepEqual(seen(p), [["a", "b"]], "side by side is not on each other");
  ov.trim(p, a.id, "out", 1);
  assert.deepEqual(seen(p), [["b"], ["a"]]);
  named(p, 2, "c", a.lane_id);
  assert.deepEqual(seen(p), [["b"], ["a"], ["c"]], "also one dropped on a taken spot of a lane");
  ov.move(p, b.id, -3);
  assert.deepEqual(seen(p), [["b"], ["a"], ["c"]], "its own lane is free there");
  ov.update(p, b.id, { x: 0.2 });
  assert.deepEqual(seen(p), [["b"], ["a"], ["c"]]);
});

test("a taken lane above is passed by a new lane right above, below everything that was higher", () => {
  const p = {}; named(p, 0, "a"); const late = named(p, 9, "late"); named(p, 0, "top", ov.addLane(p).id);
  ov.move(p, late.id, -9);
  assert.deepEqual(seen(p), [["a"], ["late"], ["top"]]);
});

test("drawing above or below swaps with what is in the way, or passes it on a new lane", () => {
  const p = {}, a = named(p, 0, "a"), b = named(p, 0, "b");
  assert.deepEqual([ov.canRestack(p, a, 1), ov.canRestack(p, a, -1), ov.canRestack(p, b, 1)], [true, false, false]);
  assert.equal(ov.restack(p, a.id, 1), true);
  assert.deepEqual(seen(p), [["b"], ["a"]]);
  ov.restack(p, a.id, -1);
  assert.deepEqual(seen(p), [["a"], ["b"]]);
  const long = {}, x = named(long, 0, "x"); named(long, 5, "y"); const over = named(long, 1, "over"); over.duration_sec = 6;
  ov.restack(long, x.id, 1);
  assert.deepEqual(seen(long), [["y"], ["over"], ["x"]], "the long one does not fit beside y, so x passes it");
  ov.restack(long, x.id, -1);
  assert.deepEqual(seen(long).map((l) => l.join()).filter(Boolean), ["y", "x", "over"]);
});

test("trim in keeps the end, never before 0 nor past the end; out sets the length", () => {
  const p = {}, o = ov.addText(p, 1);
  ov.trim(p, o.id, "in", 0.5);
  assert.deepEqual([o.start_sec, o.duration_sec], [1.5, 2.5]);
  ov.trim(p, o.id, "in", -9);
  assert.deepEqual([o.start_sec, o.duration_sec], [0, 4]);
  ov.trim(p, o.id, "in", 99);
  assert.ok(Math.abs(o.duration_sec - 0.1) < 1e-9);
  ov.trim(p, o.id, "out", -5);
  assert.equal(o.duration_sec, 0.1);
});

test("move clamps at 0; restack walks lanes and stops at the edge; removing a lane takes its overlays", () => {
  const p = {}, o = ov.addText(p, 1), l2 = ov.addLane(p);
  ov.move(p, o.id, -5);
  assert.equal(o.start_sec, 0);
  assert.equal(ov.restack(p, o.id, 1), true);
  assert.equal(o.lane_id, l2.id);
  assert.equal(ov.restack(p, o.id, 1), false);
  ov.removeLane(p, l2.id);
  assert.equal(ov.find(p, o.id), undefined);
});

test("stack order: lower lane first, then earlier start; a lane-less overlay sits at the bottom", () => {
  const p = {}, a = ov.addText(p, 5), l2 = ov.addLane(p), b = ov.addText(p, 4), c = ov.addText(p, 0);
  p.overlay_tracks.push({ id: "orphan", lane_id: "gone", start_sec: 9 });
  assert.deepEqual(ov.inStackOrder(p).map((o) => o.id), [a.id, "orphan", c.id, b.id]);
  assert.equal(l2.id, b.lane_id);
});
