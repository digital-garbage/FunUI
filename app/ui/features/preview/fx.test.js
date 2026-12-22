import test from "node:test";
import assert from "node:assert/strict";
import { fxStyle, placed, zoomScale } from "./fx.js";

test("flips, fill, crop and blur become CSS; nothing set means nothing applied", () => {
  assert.deepEqual(fxStyle({}), { transform: "", filter: "", objectFit: "contain", opacity: "" });
  const s = fxStyle({ flip_h: true, fit: "fill", crop_inset: 0.1, blur: 0.5 });
  assert.deepEqual([s.transform, s.objectFit, s.filter], ["scaleX(-1) scale(1.2500)", "cover", "blur(4.0px)"]);
});

test("zoom in ramps from 1 to 1+ratio over its frames and holds; zoom out is the reverse; fades follow the clip's edges", () => {
  const fx = { zoom: "in", zoom_ratio: 0.2, zoom_frames: 10, zoom_start_frame: 5 };
  assert.equal(zoomScale(fx, 0, 4, 25), 1);
  assert.equal(zoomScale(fx, 1, 4, 25), 1.2);
  assert.ok(Math.abs(zoomScale(fx, 0.3, 4, 25) - 1.04) < 1e-9);
  assert.equal(zoomScale({ ...fx, zoom: "out" }, 0, 4, 25), 1.2);
  assert.equal(fxStyle({ fade_in: 1 }, 0.5, 4).opacity, "0.500");
  assert.equal(fxStyle({ fade_out: 1 }, 3.5, 4).opacity, "0.500");
});

test("the picture lies in the render's frame: a crop cuts all four sides, fill cuts what sticks out, a zoom ends at the frame", () => {
  const near = (got, want) => got.forEach((x, i) => assert.ok(Math.abs(x - want[i]) < 1e-6, `${got} is not ${want}`));
  let b = placed({}, 1, [640, 640], [640, 640]);
  near([b.wide, ...b.cut], [1, 0, 0]);
  b = placed({ crop_inset: 0.2 }, 1, [640, 640], [640, 640]);          // the middle 60 % fills the frame
  near([b.wide, ...b.cut], [1 / 0.6, 0.2, 0.2]);
  b = placed({ fit: "fill" }, 1, [640, 640], [640, 640]);              // a clip in the frame's own shape: nothing to fill
  near([b.wide, ...b.cut], [1, 0, 0]);
  b = placed({ fit: "fill" }, 1, [1280, 640], [640, 640]);             // twice as wide as the frame: half of it is seen
  near([b.wide, ...b.cut], [2, 0.25, 0]);
  b = placed({}, 1, [1280, 640], [640, 640]);                          // the same without fill: bars above and below, nothing cut
  near([b.wide, ...b.cut], [1, 0, 0]);
  b = placed({}, 1.25, [640, 640], [640, 640]);                        // zoomed: a tenth of each side has left the frame
  near([b.wide, ...b.cut], [1, 0.1, 0.1]);
  const s = fxStyle({ crop_inset: 0.1, flip_h: true }, 0, 0, 25, [640, 640], [640, 640]);
  assert.equal(s.transform, "scaleX(-1)", "the crop is in the box, not in the scale");
  assert.equal(s.box.frame, 1);
  assert.equal(fxStyle({ blur: 0.5 }, 0, 0, 25, [640, 640], [640, 320]).filter, "blur(calc(min(100cqw, 100cqh * 2.00000) * 0.015625))", "10 of the render's 640 pixels");
});
