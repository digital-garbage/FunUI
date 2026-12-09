"""Sequence parallel over several cards gives the same numbers as one card running the blocks in order (CPU "cards")."""

import pytest
import torch

from engine.models.h3 import dit, parallel

HIDDEN, HEADS, HD, FFN, TDIM = 48, 6, 8, 64, 16


def make_blocks(n, seed=0):
    torch.manual_seed(seed)
    blocks = [dit.DiTBlock(HIDDEN, HEADS, HD, FFN, TDIM, 1e-6, 1e-6, dtype=torch.float32) for _ in range(n)]
    for blk in blocks:
        for p in blk.parameters():
            torch.nn.init.normal_(p, std=0.2)
    return blocks


def setup(s=23, seed=1):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(s, HIDDEN, generator=g)
    t_emb = torch.randn(2, TDIM, generator=g)                       # two timesteps -> mod rows 0..5
    per_token = torch.randint(0, 6, (7,), generator=g)
    segments = [(0, 5, 1), (5, 12, per_token), (12, s, 3)]
    half = HD // 4
    rope = (torch.randn(1, s, 1, half, generator=g), torch.randn(1, s, 1, half, generator=g))
    return h, t_emb, segments, rope


def sequential(blocks, h, t_emb, segments, rope, attend=None):
    x = h.clone()
    for i, blk in enumerate(blocks):
        info = {"heads": HEADS, "head_dim": HD, "block_index": i}
        x = blk(x, t_emb, segments, rope, attend, info)
    return x


@pytest.mark.parametrize("cards", [1, 2, 3, 4, 6])
def test_same_numbers_as_one_card(cards):
    blocks = make_blocks(3)
    h, t_emb, segments, rope = setup()
    want = sequential(blocks, h, t_emb, segments, rope)
    got = parallel.run_blocks([blocks] * cards, h, t_emb, segments, rope)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (got - want).abs().max()


def test_attention_hook_sees_its_heads_and_the_whole_sequence():
    blocks = make_blocks(2)
    h, t_emb, segments, rope = setup()
    seen = []

    def attend(q, k, v, info):
        seen.append((q.shape[1], q.shape[2], info["head_offset"], info["all_heads"]))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    parallel.run_blocks([blocks] * 4, h, t_emb, segments, rope, attend=attend)
    assert sorted({s[:2] for s in seen}) == [(1, 23), (2, 23)]       # 6 heads over 4 cards: 2, 2, 1, 1
    assert {s[3] for s in seen} == {HEADS}
    assert sorted({s[2] for s in seen}) == [0, 1, 2, 3, 4, 5][:0] + [0, 2, 4, 5]


def test_an_error_on_one_card_ends_the_step_for_all():
    blocks = make_blocks(2)
    h, t_emb, segments, rope = setup()

    def attend(q, k, v, info):
        if info["head_offset"] == 2:
            raise ValueError("boom")
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    with pytest.raises(ValueError, match="boom"):
        parallel.run_blocks([blocks] * 3, h, t_emb, segments, rope, attend=attend)


def test_more_cards_than_heads_is_refused():
    blocks = make_blocks(1)
    h, t_emb, segments, rope = setup()
    with pytest.raises(ValueError):
        parallel.run_blocks([blocks] * 7, h, t_emb, segments, rope)
