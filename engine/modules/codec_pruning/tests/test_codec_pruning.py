"""Codec pruning: the layout leaves dropped reference rows out and keeps the others where they were; the masks keep what moves or has detail."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from engine.models.h3 import dit, references
from engine.modules.codec_pruning import prune


def _block(kind, vt, h, w, keep=None):
    z = torch.randn(1, 24, vt, h, w)
    b = {"kind": kind, "latent": z, "latent_h": h, "latent_w": w, "ref_audio_t": 0}
    if kind == "video":
        b["latent_t"] = vt
    if keep is not None:
        b["keep"] = keep
    return b


def test_the_layout_drops_masked_rows_and_keeps_the_positions_of_the_rest():
    h = w = 8                                                   # 4 x 4 rows a frame
    keep = torch.zeros(2, 4, 4, dtype=torch.bool)
    keep[0, 1, 2] = keep[1, 3, 0] = keep[1, 0, 0] = True
    whole = dit.PackedLayout(3, 2, 8, 8, 0, refs=[_block("video", 2, h, w)])
    cut = dit.PackedLayout(3, 2, 8, 8, 0, refs=[_block("video", 2, h, w, keep)])
    assert cut.seq_len == whole.seq_len - (32 - 3)
    assert (cut.ref_start, cut.ref_end) == (3, 6) and (whole.ref_start, whole.ref_end) == (3, 35)
    flat = keep.reshape(-1)
    assert torch.equal(cut.position_ids[3:6], whole.position_ids[3:35][flat])
    assert torch.equal(cut.position_ids[6:], whole.position_ids[35:])          # the target rows are where they were
    assert [s for s in cut.segments if s[2] == "ref_img"] == [(3, 6, "ref_img")]


def test_a_picture_keeps_only_masked_rows_and_a_wrong_mask_is_refused():
    keep = torch.zeros(1, 2, 2, dtype=torch.bool)
    keep[0, 1, 1] = True
    layout = dit.PackedLayout(2, 1, 4, 4, 0, refs=[_block("image", 1, 4, 4, keep)])
    assert (layout.ref_start, layout.ref_end) == (2, 3)
    with pytest.raises(ValueError, match="codec pruning mask"):
        dit.PackedLayout(2, 1, 4, 4, 0, refs=[_block("image", 1, 4, 4, torch.ones(1, 3, 3, dtype=torch.bool))])


def test_the_kept_rows_of_a_reference_are_those_of_the_whole_one_and_noise_stays_per_row():
    model = dit.MiniMaxH3Model.__new__(dit.MiniMaxH3Model)
    z = torch.randn(1, 24, 2, 4, 4)
    keep = torch.rand(2, 2, 2) > 0.5
    pack = lambda t: dit.patchify_video(t, (1, 2, 2))
    full = model._cond_rows([z], pack, 0.5, 7, "cpu")
    some = model._cond_rows([z], pack, 0.5, 7, "cpu", keeps=[keep])
    assert torch.equal(some, full[keep.reshape(-1)])


def test_make_payload_lines_the_masks_up_with_the_latents():
    keep = torch.ones(1, 2, 2, dtype=torch.bool)
    keep[0, 0, 0] = False
    payload = dit.make_payload(refs=[_block("image", 1, 4, 4, keep), _block("image", 1, 4, 4)])
    assert payload["cond_video_keep"][0] is keep and payload["cond_video_keep"][1] is None
    assert "cond_video_keep" not in dit.make_payload(refs=[_block("image", 1, 4, 4)])


def test_the_encoder_hands_a_mask_on_and_checks_it_against_the_latent():
    frames = torch.zeros(1, 64, 64, 3)
    block = {"kind": "image", "frames": frames, "latent_h": 4, "latent_w": 4}
    encode = lambda f: torch.zeros(1, 24, 1, 4, 4)
    block["keep"] = torch.ones(1, 2, 2, dtype=torch.bool)
    assert references.encode_blocks([block], encode, None)[0]["keep"].shape == (1, 2, 2)
    block["keep"] = torch.ones(1, 3, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="mask"):
        references.encode_blocks([block], encode, None)


def test_the_token_frames_follow_the_vae_of_h3():
    assert prune.token_frames(22) == [0, 1, 5, 9, 13, 17, 18]            # 17n + 5 frames -> 5n + 2 token frames
    assert len(prune.token_frames(39)) == 12


def test_a_still_background_is_dropped_and_a_moving_square_is_kept():
    g = np.random.default_rng(0)
    base = g.integers(0, 255, (1, 128, 192, 3), dtype=np.uint8)
    frames = np.repeat(base, 22, axis=0).copy()
    for i in range(22):
        frames[i, 20:60, 10 + 3 * i: 50 + 3 * i] = g.integers(0, 255, (40, 40, 3), dtype=np.uint8)
    keep = prune.keep_mask(frames, True, 0.7)
    assert tuple(keep.shape) == (7, 4, 6)
    assert 1.0 - float(keep.float().mean()) >= 0.69
    later = keep[1:]
    assert later[:, :2, :4].any((1, 2)).all() and not later[:, 2:].any()       # the square's rows stay in every token frame, the still rows below go
    assert prune.keep_mask(frames[:1], False).shape == (1, 4, 6)


def test_a_picture_keeps_its_detail_and_loses_its_flat_side():
    picture = np.full((1, 128, 192, 3), 128, np.uint8)
    picture[:, :, 96:] = np.random.default_rng(0).integers(0, 255, (128, 96, 3), dtype=np.uint8)
    keep = prune.keep_mask(picture, False)[0]
    assert keep[:, 3:].all() and not keep[:, :3].any()


def test_a_sliding_view_is_motion_without_residual_and_blocks_the_encoder_skips_are_still():
    wide = np.kron(np.random.default_rng(0).integers(40, 215, (16, 40)), np.ones((8, 8)))[..., None].repeat(3, 2).astype(np.uint8)
    clip = np.stack([wide[:, 8 * i: 8 * i + 192] for i in range(5)])
    motion, residual = prune.spent(clip, prune.CLIP)
    assert motion[0].max() == 0 and (motion[1][0] == 8.0).all()                # the first frame has nothing to move from
    assert not motion[1][1:, 1:5].any()                                        # their vector follows from the blocks around them
    assert not residual[1][:, :5].any() and residual[0].min() > 10             # only the edge that slides in is new


def test_a_flat_clip_keeps_one_token_and_an_odd_size_is_refused():
    assert int(prune.keep_mask(np.full((22, 64, 64, 3), 90, np.uint8), True).sum()) == 1
    with pytest.raises(ValueError, match="not a multiple"):
        prune.keep_mask(np.zeros((1, 40, 64, 3), np.uint8), False)


def test_the_run_note_says_what_was_kept():
    from engine.models.h3 import server
    keep = torch.zeros(1, 2, 2, dtype=torch.bool)
    keep[0, 0, 0] = True
    refs = [_block("image", 1, 4, 4, keep), {"kind": "audio", "ref_audio_t": 3}]
    note = server._pruned_note(refs)
    assert note.startswith("kept 1 of 4 reference tokens (25%): picture 1: 1 of 4")
    assert server._pruned_note([refs[1]]).startswith("there is no reference")


def test_a_reference_the_codec_cannot_read_is_used_whole(monkeypatch):
    from engine.models.h3 import references
    from engine.modules.codec_pruning import server
    said = []

    def broken(rgb, clip, share):
        raise RuntimeError("no x264 today")
    monkeypatch.setattr(server.prune, "keep_mask", broken)
    blocks = [{"kind": "image", "frames": torch.rand(1, 64, 64, 3), "latent_h": 4, "latent_w": 4}]
    server.start(blocks, 0.7, True, said.append)
    made = references.encode_blocks(blocks, lambda f: torch.zeros(1, 24, 1, 4, 4), None)
    assert "keep" not in made[0] and len(said) == 1 and "used whole" in said[0] and "no x264 today" in said[0]


def test_both_spellings_of_the_vector_flag_are_understood_and_a_library_without_it_is_refused(monkeypatch):
    from types import SimpleNamespace

    import av.codec.context as context
    from engine.modules.codec_pruning import prune, server
    for names, there in ((("export_mvs",), True), (("EXPORT_MVS",), True), ((), False)):
        monkeypatch.setattr(context, "Flags2", SimpleNamespace(**{n: 1 for n in names}))
        assert prune.available() is there and (server.unavailable() is None) is there


def test_a_run_without_anything_to_prune_says_so_once():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.codec_pruning import server
    for blocks, pictures, said in (([], True, "no reference picture or clip"), ([{"kind": "image", "frames": None}], False, "Prune pictures too is off")):
        run = ModuleRun("codec_pruning", {"enabled": True, "pictures": pictures}, RunHooks(), None)
        server.prepare(run)
        for _ in range(2):
            run.values["ref_prune"]["start"](blocks)
        assert len(run.notes) == 1 and said in run.notes[0]
