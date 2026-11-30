"""The explorer's learning maths, with v5's cases (numpy)."""

import random

import numpy as np
import pytest


def _srow(reward, arms, spread, sig=(2, 0, 9)):
    return {"reward": reward, "rows": {"arms": np.array(arms), "sig": np.array(list(sig)), "spread": np.array(spread)}}


def _cond(seed, n=16):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def _combo_row(reward, cond, arms=(0, 1), tarms=(2, 1), rarms=(1, 1, 1, 1, 1), spread=0.3, sig=(2, 0, 9)):
    return {"reward": reward, "rows": {"arms": np.array(list(arms)), "tarms": np.array(list(tarms)),
                                       "rarms": np.array(list(rarms)), "sig": np.array(list(sig)),
                                       "spread": np.array(spread), "cond": cond.astype(np.float16)}}


def _row(reward, arms, sig):
    return {"reward": reward, "rows": {"arms": np.array(arms), "sig": np.array(sig)}}


def test_split_is_by_depth_and_even():
    from engine.modules.attention_bandit.learn import split
    parts = split(list(range(10)), 4)
    assert [len(p) for p in parts] == [3, 3, 2, 2] and sum(parts, []) == list(range(10))
    assert split([5, 6], 4) == [[5], [6]]


def test_a_fresh_key_mostly_stays_as_is_and_a_liked_arm_takes_over():
    from engine.modules.attention_bandit.learn import STAY, counts, draw
    rng = random.Random(0)
    table = counts([], [2, 0, 9], 2)
    stay = sum(a == STAY for _ in range(300) for a in draw(table, rng))
    assert stay > 0.5 * 600                     # head start keeps a new key close to the plain model
    rows = [_row(1.0, [0, 2], [2, 0, 9]) for _ in range(12)]
    liked = counts(rows, [2, 0, 9], 2)
    picks = [draw(liked, rng) for _ in range(200)]
    assert sum(p[0] == 0 for p in picks) > 120 and sum(p[1] == 2 for p in picks) > 120


def test_a_dislike_pushes_away_and_other_layouts_and_neutral_ratings_are_ignored():
    from engine.modules.attention_bandit.learn import counts
    rows = [_row(-1.0, [0, 1], [2, 0, 9]), _row(1.0, [2, 2], [2, 0, 10]), _row(0.0, [2, 2], [2, 0, 9])]
    t = counts(rows, [2, 0, 9], 2)
    assert t[0][0] == [0.0, 1.0] and t[0][2] == [0.0, 0.0] and t[1][1] == [0.0, 1.0]


def test_the_size_moves_toward_liked_and_away_from_disliked_and_ignores_unchanged_runs():
    from engine.modules.attention_bandit.learn import LEARN_MAX, SPREAD_MIN, START_SPREAD, learned_spread
    sig = [2, 0, 9]
    assert learned_spread([], sig) == START_SPREAD
    assert learned_spread([_srow(1.0, [0, 1], 0.4)], sig) > START_SPREAD
    assert learned_spread([_srow(-1.0, [0, 1], 0.4)], sig) < START_SPREAD
    assert learned_spread([_srow(1.0, [1, 1], 0.4)], sig) == START_SPREAD           # nothing changed
    assert learned_spread([_srow(1.0, [0, 1], 0.4, sig=(3, 0, 9))], sig) == START_SPREAD   # other layout
    assert learned_spread([_srow(1.0, [0, 0], 0.5)] * 30, sig) == pytest.approx(LEARN_MAX, abs=1e-3)
    assert SPREAD_MIN <= learned_spread([_srow(-1.0, [0, 0], 0.5)] * 30, sig) <= LEARN_MAX


def test_dislikes_of_small_changes_never_grow_the_size():
    from engine.modules.attention_bandit.learn import START_SPREAD, learned_spread
    assert learned_spread([_srow(-1.0, [0, 1], 0.1)] * 20, [2, 0, 9]) == START_SPREAD
    assert learned_spread([_srow(-1.0, [0, 1], 0.4)] * 20, [2, 0, 9]) < START_SPREAD


def test_the_log_names_exact_blocks_and_skips_the_unchanged():
    from engine.modules.attention_bandit.learn import describe
    groups = [[2, 3, 4], [9, 10, 29, 30], [34, 35], [41, 42]]
    assert describe(groups, [1, 1, 1, 1], 0.2) == ""
    assert describe(groups, [0, 1, 2, 0], 0.2) == "sharper 0.8x at blocks 2-4,41-42; looser 1.2x at blocks 34-35"


def test_the_log_counts_rated_runs():
    from engine.modules.attention_bandit.learn import tally
    rows = [_row(1.0, [1], [1, 0, 0]), _row(-1.0, [1], [1, 0, 0]), _row(-1.0, [1], [1, 0, 0])]
    assert tally(rows) == "3 rated runs (1 liked, 2 disliked)"
    assert tally([]) == "0 rated runs (0 liked, 0 disliked)"


def test_the_same_prompt_counts_fully_another_prompt_counts_for_the_floor_and_unknown_in_between():
    from engine.modules.attention_bandit.learn import FLOOR, UNKNOWN, similarity, weights_of
    a, b = _cond(1), _cond(2)
    assert similarity(a, a) == pytest.approx(1.0)
    assert similarity(a, b) < 0.01 and similarity(a, None) is None and similarity(None, a) is None
    rows = [{"reward": 1.0, "rows": {"cond": a.astype(np.float16)}}, {"reward": 1.0, "rows": {"cond": b.astype(np.float16)}},
            {"reward": 1.0, "rows": {}}]
    w, sims = weights_of(rows, a)
    assert w[0] == pytest.approx(1.0, abs=1e-3) and w[1] == pytest.approx(FLOOR, abs=0.02) and w[2] == UNKNOWN


def test_counts_use_the_weights():
    from engine.modules.attention_bandit.learn import counts
    rows = [_row(1.0, [0], [1, 0, 0]), _row(1.0, [0], [1, 0, 0])]
    assert counts(rows, [1, 0, 0], 1, weights=[1.0, 0.1])[0][0][0] == pytest.approx(1.1)
    rows[0]["rows"]["tarms"] = np.array([2])
    assert counts(rows, [1, 0, 0], 1, "tarms")[0][2] == [1.0, 0.0]          # only the row that has the field


def test_a_combination_liked_on_this_prompt_is_reused_and_one_liked_on_another_is_not():
    from engine.modules.attention_bandit.learn import make_plan
    here, other = _cond(1), _cond(2)
    rows = [_combo_row(1.0, here) for _ in range(8)]
    rng = random.Random(0)
    plans = [make_plan(rows, here, [2, 0, 9], 2, True, regions=True, rng=rng) for _ in range(40)]
    reused = [p for p in plans if p["recipe"]]
    assert len(reused) > 30 and all(p["same"] == 8 for p in plans)
    assert sum(p["arms"][0] == 0 for p in reused) > 0.6 * len(reused)         # mostly the recipe, some groups re-drawn
    away = [make_plan(rows, other, [2, 0, 9], 2, True, regions=True, rng=rng) for _ in range(40)]
    assert not any(p["recipe"] for p in away) and all(p["same"] == 0 for p in away)


def test_disliked_combinations_are_not_a_recipe():
    from engine.modules.attention_bandit.learn import make_plan
    here = _cond(1)
    rows = [_combo_row(-1.0, here) for _ in range(8)]
    assert not any(make_plan(rows, here, [2, 0, 9], 2, True, regions=True, rng=random.Random(i))["recipe"] for i in range(30))
