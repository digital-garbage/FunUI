"""The text dials that ratings set: what the votes teach, and the way from the ratings to the tiny model's own layers and back."""

import numpy as np
import pytest
import torch

from backend.jobs import JobFailed
from client import learning, taste
from engine.models.h3 import server as h3
from engine.modules.attention_steering import client, text_dials
from engine.modules.text_reading import SETTINGS as READING
from engine.tests import tiny_h3

ON = {"enabled": True}


def rated(amounts, reward=1., faults=None, reading="once", name="x"):
    rows = {text_dials.ROW: np.array(amounts, "f4"), text_dials.READ: np.array([text_dials.READINGS.index(reading)], "u1")}
    return {"prompt_id": f"{name}{amounts}", "reward": reward, "rows": rows, **({"faults": faults} if faults else {})}


def average(faults, reward=-1., amounts=(0., 0., -.25)):
    return np.mean([text_dials.choose([rated(amounts, reward, faults, name=f"{s}-{i}") for i in range(6)], None)[0] for s in range(12)], 0)


def test_the_first_clip_starts_from_a_softer_end():
    assert text_dials.choose([], None) == ([0., 0., -.25], 0)


def test_a_missing_action_raises_the_early_blocks_and_a_missed_prompt_all_of_them():
    calm = average(None, 1.)
    assert average({"motion": "missing"})[0] > calm[0] + .1
    assert (average({"adherence": "missing"}) > calm + .1).all()
    extra = average({"adherence": "extra"})
    assert extra[1] > calm[1] and extra[2] > calm[2] + .1


def test_likes_are_followed():
    rng, rows = np.random.default_rng(0), []
    for i in range(50):
        a = [rng.uniform(*text_dials.RANGES[n]) for n in text_dials.NAMES]
        rows.append(rated(a, 1. if a[1] < -.1 else -1., name=str(i)))
    assert np.mean([text_dials.choose(rows[:n], None)[0][1] for n in range(40, 51)]) < -.15
    assert text_dials.choose(rows, None) == text_dials.choose(rows, None)


def test_steady_likes_neither_drift_nor_freeze():
    ran = []
    for seed in range(4):
        rows = []
        for i in range(60):
            rows.append(rated(text_dials.choose(rows, None)[0], name=f"{seed}-{i}"))
        ran.append([r["rows"][text_dials.ROW] for r in rows])
    ran = np.array(ran)
    early, late = ran[:, :20], ran[:, -20:]
    assert (abs(late.mean((0, 1)) - early.mean((0, 1))) < .12).all()
    assert (late.std(1).mean(0) > .05).all()


def test_amounts_never_leave_their_range():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(60):
        got, count = text_dials.choose(rows, None)
        assert count == i and all(text_dials.RANGES[n][0] <= x <= text_dials.RANGES[n][1] for n, x in zip(text_dials.NAMES, got))
        assert got[2] >= text_dials.ALONE + 2/3 * min(got[1], 0.) - 1e-3
        rows.append(rated(got, rng.choice([-1., 1.]), name=str(i)))
    assert text_dials.within([0., -.3, -.5]) == pytest.approx([0., -.3, -.5])
    assert text_dials.within([-1., 0., -1.]) == pytest.approx([0., 0., -.3])


def test_each_way_of_reading_learns_for_itself():
    assert text_dials.READINGS == tuple(o["value"] for o in READING["reading"]["options"])
    rows = [rated([0., 0., 0.], reading="twice")] * 3 + [rated([0., 0., 0.])]
    assert [text_dials.choose(rows, None, r)[1] for r in ("once", "twice", "at_once", "unheard of")] == [1, 3, 0, 0]


@pytest.mark.parametrize("broken", [{}, {text_dials.ROW: np.zeros(2)}, {text_dials.ROW: np.full(3, np.nan)}, {text_dials.READ: np.zeros((0,), "u1")}])
def test_broken_and_older_records_teach_nothing(broken):
    row = rated([0., 0., 0.])
    row["rows"] = {**row["rows"], **broken} if broken else {}
    assert text_dials.choose([row], None)[1] == 0


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(h3, "H3", tiny_h3.TinyH3)
    monkeypatch.setattr(h3, "mp4_bytes", lambda *a, **k: b"")
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    return tiny_h3.Bench(tmp_path)


def send(bench, dials="drawn", **settings):
    """The request with what the ratings drew for it; `dials` replaces the drawn ones."""
    manifest, pending, notes = learning.prepare({**bench.request({"attention_steering": ON, **settings}), "taste": {"key": "fox"}})
    if dials != "drawn":
        manifest["learned"]["attention_steering"]["text_dials"] = dials
    made = bench.clip(manifest, job=repr((dials, settings)))
    kept = {n: learning.decode_array(e) for n, e in made.captures.get("attention_steering", {}).items()}
    return made, kept, pending, notes


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.latents, b.latents))


def test_from_the_ratings_to_the_model_and_back(bench):
    first, kept, pending, notes = send(bench)
    assert any("late -0.25" in n for n in notes) and any("text dials +0.00/+0.00/-0.25" in str(n) for n in first.notes)
    assert kept[text_dials.ROW] == pytest.approx([0., 0., -.25]) and kept[text_dials.READ] == [0]
    learning.finish("one", pending, {"captures": first.captures})
    taste.rate("one", "liked")
    _, _, _, notes = send(bench)
    assert any(n.startswith("attention_steering: 1 ratings of the text dials") for n in notes)


def test_every_dial_moves_the_clip_like_its_slider_and_leaves_no_trace(bench):
    plain = send(bench, [0., 0., 0.])[0]
    for at, name in enumerate(text_dials.NAMES):
        drawn = [0., 0., 0.]
        drawn[at] = -.25
        learned = send(bench, drawn)[0]
        assert not same(plain, learned)
        by_hand, kept, _, _ = send(bench, [.5, .3, .3], text_reading={**ON, name: -.25})             # what is set by hand wins, and teaches
        assert same(learned, by_hand) and kept[text_dials.ROW] == pytest.approx(drawn)
    assert same(plain, send(bench, [0., 0., 0.])[0])


def test_the_reading_is_recorded_and_a_switched_off_module_counts_for_nothing(bench):
    assert send(bench, text_reading={**ON, "reading": "at_once"})[1][text_dials.READ] == [3]
    made, kept, _, _ = send(bench, [0., 0., -.25], text_reading={"enabled": False, "late": -1., "reading": "twice"})
    assert kept[text_dials.READ] == [0] and kept[text_dials.ROW] == pytest.approx([0., 0., -.25])


def test_forced_strength_and_an_older_app_leave_the_words_alone(bench):
    plain = send(bench, [0., 0., 0.])
    older = send(bench, None)
    assert same(plain[0], older[0]) and older[1][text_dials.ROW] == pytest.approx([0., 0., 0.])
    forced = send(bench, attention_steering={**ON, "force": True, "force_prompt": 1.})
    assert text_dials.ROW not in forced[1]


@pytest.mark.parametrize("bad", [[0., 0.], [0., 0., 2.], [0., 0., float("nan")], [0., 0., "x"]])
def test_broken_dials_are_refused(bench, bad):
    with pytest.raises(JobFailed, match="Invalid text dials"):
        send(bench, bad)


def test_the_client_sends_them_beside_the_amounts(bench):
    run = learning.PrepareRun(client.KIND, {}, taste.Handle("fox"), prompt="a fox")
    assert client.prepare(run)[0]["text_dials"] == [0., 0., -.25]
