"""Camera conditioning: identity changes nothing, the scores depend only on the cameras' relative projection, tensors follow the input."""

import types

import pytest
import torch
import torch.nn.functional as F

from engine.models.h3.spark import camera as C
from engine.models.h3.spark.rola import Rola


def fake_layout(frames=6, frame_rows=4, text=3, cond=None):
    segs = [(0, text, "text")]
    row = text
    cond_frames = []
    for idx, vt in cond or []:
        n = vt * frame_rows
        segs.append((row, row + n, "cond"))
        cond_frames.append((row, row + n, idx, vt))
        row += n
    segs.append((row, row + frames * frame_rows, "video"))
    return types.SimpleNamespace(segments=segs, seq_len=row + frames * frame_rows, signature=(text, frames, 8, 8, 0), cond_frames=cond_frames)


def qkv(s, d=64, h=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(1, h, s, d, generator=g) for _ in range(3))


def test_with_every_projection_the_identity_attention_is_unchanged(monkeypatch):
    monkeypatch.setattr(C, "intrinsics", lambda: torch.eye(3))
    lay = fake_layout()
    cam = C.Camera(C.preset_poses("static", 0, 200))
    q, k, v = qkv(lay.seq_len)
    (q2, k2, v2), P = cam.encode(q, k, v, lay)
    assert torch.allclose(P, torch.eye(4).expand_as(P))
    out = cam.decode(F.scaled_dot_product_attention(q2, k2, v2), P)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5)


def test_scores_depend_on_the_relative_projection_only():
    lay = fake_layout()
    q, k, v = qkv(lay.seq_len)
    cam = C.Camera(C.preset_poses("pan", 1.0, 200))
    (q2, k2, _), P = cam.encode(q, k, v, lay)
    i, j = lay.seq_len - 1, lay.seq_len - 9                          # two picture rows of different frames
    cq, ck = q[0, 0, i, -32:].reshape(8, 4), k[0, 0, j, -32:].reshape(8, 4)
    want = sum(cq[d] @ (P[i] @ torch.linalg.inv(P[j])) @ ck[d] for d in range(8))
    got = (q2[0, 0, i, -32:] * k2[0, 0, j, -32:]).sum()
    assert torch.allclose(got, want, rtol=1e-3, atol=1e-3)
    # moving every camera by one common pose (before the first frame is made the origin) changes nothing
    shift = torch.eye(4)
    shift[:3, 3] = torch.tensor([0.3, -0.2, 0.5])
    moved = C.Camera(shift @ C.preset_poses("pan", 1.0, 200))
    (q3, k3, _), _ = moved.encode(q, k, v, lay)
    assert torch.allclose(q3, q2, atol=1e-4) and torch.allclose(k3, k2, atol=1e-4)


def test_the_output_is_mapped_back_with_the_same_matrices_it_was_made_under():
    lay = fake_layout()
    q, k, v = qkv(lay.seq_len)
    cam = C.Camera(C.preset_poses("orbit", 1.0, 200))
    (q2, k2, v2), P = cam.encode(q, k, v, lay)
    assert torch.allclose(cam.decode(v2, P), v, atol=1e-4)           # v' = P^-1 v, so P v' = v


def test_other_dimensions_and_rows_without_a_camera_are_untouched():
    lay = fake_layout()
    q, k, v = qkv(lay.seq_len)
    cam = C.Camera(C.preset_poses("dolly", 2.0, 200))
    (q2, k2, v2), P = cam.encode(q, k, v, lay)
    assert torch.equal(q2[..., :-32], q[..., :-32])
    assert torch.allclose(q2[:, :, :3], q[:, :, :3]) and torch.allclose(v2[:, :, :3], v[:, :, :3])       # text rows: identity


def test_a_finished_chunk_in_view_has_its_own_earlier_camera():
    lay = fake_layout(frames=5, cond=[(-17, 5)])
    cam = C.Camera(C.preset_poses("dolly", 3.0, 400))
    cam.origin = 34
    P = cam.rows(lay, torch.device("cpu"), torch.float32)
    a, b, idx, vt = lay.cond_frames[0]
    assert not torch.allclose(P[a], P[-1]), "the earlier chunk stands at an earlier place on the path"
    cam.origin = 34
    assert torch.equal(P[a], cam.rows(lay, torch.device("cpu"), torch.float32)[a])


def test_poses_are_relative_to_the_first_frame_and_translation_is_squeezed():
    c2w = C.preset_poses("dolly", 5.0, 48)
    P = C.projections(c2w)
    k4 = torch.eye(4)
    k4[:3, :3] = C.intrinsics()
    assert torch.allclose(P[0], k4, atol=1e-6)                       # the first frame is the origin
    moved = torch.linalg.inv(k4) @ P[-1]
    r = float(c2w[-1, 2, 3])
    assert float(moved[:3, 3].norm()) == pytest.approx(float(torch.log1p(torch.tensor(r)) / 4), rel=1e-4)


def test_presets_and_frame_cadence():
    assert [C.latent_pixel_frame(k) for k in range(7)] == [0, 4, 8, 12, 16, 17, 21]
    for kind in C.PRESETS:
        assert C.preset_poses(kind, 1.0, 10).shape == (10, 4, 4)
    with pytest.raises(ValueError, match="camera move"):
        C.preset_poses("zoom", 1.0, 5)


def test_rola_with_the_identity_camera_gives_what_it_gave_without():
    from engine.models.h3.spark.tests.test_spark import layout as lay_of, qkv as qkv_of, rope_for, weights
    lay = lay_of()
    s = 4 + 384
    q, k, v = qkv_of(s)
    rola = Rola({0: weights(gate_bias=-1e4)}, chunk_latents=1, dense_chunks=1, ratio=1.0)
    plain = rola(q, k, v, {"block_index": 0, "layout": lay, "rope": rope_for(s)})
    assert torch.allclose(plain, F.scaled_dot_product_attention(q, k, v), atol=1e-4)
