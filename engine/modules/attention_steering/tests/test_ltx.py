from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.hooks import RunHooks
from client import learning, taste
from engine.modules.attention_steering import GROUPS, LEVERS, MAX_RANGE, client, ltx, ltx_learn


def clip(amounts, reward=1., faults=None, **rows):
    row = {"prompt_id": repr(amounts), "reward": reward, "rows": {"focus": np.broadcast_to(np.asarray(amounts, "f4").reshape(-1, 1), (3, GROUPS)).copy(), **rows}}
    return {**row, "faults": faults} if faults else row


def asked(rows, least=0., cond=None):
    notes = []
    return np.array(ltx_learn.prepare(SimpleNamespace(note=notes.append), rows, cond, least)["amounts"]), notes


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_pull_reaches_the_same_place_one_frame_earlier(dtype):
    q, k = torch.randn(2, 2, 4, 5*12, 32, generator=torch.Generator().manual_seed(1)).to(dtype)
    out = ltx.toward_previous(q, k, 5, .24)
    assert out.dtype == dtype and torch.equal(out[:, :, :12], q[:, :, :12])
    change = ((out - q).float() @ k.float().transpose(-1, -2)) / 32**.5
    rows = torch.arange(12, 60)
    gained = change[:, :, rows, rows - 12] - change[:, :, rows, rows]
    assert torch.allclose(gained, torch.full_like(gained, .24), atol=.02 if dtype == torch.float32 else .06)
    assert change.abs().max() <= 2*.24*1.1


def test_two_equal_frames_stay_as_they_are():
    q, k = torch.randn(1, 1, 24, 8), torch.randn(1, 1, 12, 8).repeat(1, 1, 2, 1)
    assert torch.equal(ltx.toward_previous(q, k, 2, .24), q)
    assert ltx.toward_previous(q, k, 5, .24) is q and ltx.toward_previous(q, k, 1, .24) is q


def job(learned=None, settings=None, **values):
    notes, kept, hooks = [], {}, RunHooks()
    hooks.state.steps = 1
    given = {"sound_layers": True, "picture_width": 6, "prompt": torch.randn(1, 4, 10, generator=torch.Generator().manual_seed(2)), **values}
    made = SimpleNamespace(values=given, hooks=hooks, learned=learned, settings=settings or {}, note=notes.append,
                           capture=lambda name, value: kept.__setitem__(name, value))
    ltx.sample(made)
    return made, notes, kept


def finish(made):
    for hook in made.hooks.points.get("step_after", ()):
        hook(0, None, None)


def test_each_lever_changes_its_own_layers_and_only_its_quarter():
    amounts = np.zeros((3, 4))
    amounts[0, 1], amounts[2, 3] = .2, -.1
    made, notes, kept = job({"amounts": amounts.tolist()})
    call = made.hooks.wrap("attention", lambda q, k, v, info: torch.ones(1))
    q = torch.randn(1, 1, 24, 8)
    got = {(kind, block): float(call(q, q, q, {"kind": kind, "block_index": block, "blocks": 48, "frames": 2}))
           for kind in (*ltx.LAYERS, "audio_text", "audio_self", "video_to_audio") for block in (0, 12, 23, 24, 47)}
    changed = {key: round(x, 3) for key, x in got.items() if x != 1}
    assert changed == {("video_text", 12): 1.2, ("video_text", 23): 1.2, ("audio_to_video", 47): .9}
    finish(made)
    assert notes[-1].startswith("Steering applied,")
    assert np.allclose(kept["focus"], amounts) and kept["cond"].numel() == 10


def test_a_fault_in_the_pull_leaves_the_clip_alone_and_teaches_nothing():
    made, notes, kept = job({"amounts": [[0]*4, [.1]*4, [0]*4]})
    call = made.hooks.wrap("attention", lambda q, k, v, info: q)
    q = torch.randn(1, 1, 24, 8)
    assert call(q, q, q, {"kind": "video_self", "block_index": 0, "blocks": 48}) is q        # frames missing
    finish(made)
    assert "stopped with an error" in notes[-1] and not kept


def test_forced_strength_uses_all_three_sliders_and_teaches_nothing():
    made, notes, kept = job({}, {"force": True, "force_prompt": 2., "force_sound": -1.})
    call = made.hooks.wrap("attention", lambda q, k, v, info: torch.ones(1))
    info = {"block_index": 30, "blocks": 48, "frames": 2}
    assert call(None, None, None, {**info, "kind": "video_text"}) == 3 and call(None, None, None, {**info, "kind": "audio_to_video"}) == 0
    finish(made)
    assert "Nothing is learned" in notes[-1] and not kept


@pytest.mark.parametrize("bad", [[[.1]*4]*2, [[1.]*4]*3, [[float("nan")]*4]*3])
def test_broken_amounts_are_refused(bad):
    with pytest.raises(ValueError):
        job({"amounts": bad})


def test_the_sound_half_of_the_prompt_is_never_moved():
    way = ltx_learn.base64.b64encode(np.ones(6, "<f2").tobytes()).decode()
    made, _notes, _kept = job({"amounts": [[0]*4]*3, "direction": way})
    before, after = made.values["prompt"], made.values["steered_prompt"]
    assert torch.equal(before[..., 6:], after[..., 6:]) and not torch.equal(before[..., :6], after[..., :6])
    assert not ltx.nudge({"prompt": before}, way, 7) and not ltx.nudge({"prompt": before}, None, 6)


def test_amounts_follow_what_is_liked():
    rng, rows = np.random.default_rng(0), []
    for i in range(40):
        a = rng.uniform(-.12, .12, 3)
        rows.append({**clip(a, 1. if a[1] > .02 else -1.), "prompt_id": str(i)})
    ran = np.array([asked(rows[:n])[0].mean(1) for n in range(30, 41)])
    assert ran[:, 1].mean() > .05 and abs(ran).max() <= MAX_RANGE
    assert np.array_equal(asked(rows)[0], asked(rows)[0])


@pytest.mark.parametrize("faults,lever,way", [({"motion": "little"}, 1, -1), ({"motion": "excessive"}, 1, 1), ({"quality": "flicker"}, 1, 1)])
def test_a_complaint_with_a_direction_goes_that_way(faults, lever, way):
    ran = [asked([{**clip([0., 0., 0.], -1., faults), "prompt_id": f"{s}-{i}"} for i in range(5)])[0][lever].mean() for s in range(12)]
    assert np.mean(ran) * way > .03


def test_a_missed_prompt_raises_the_pull_to_it():
    assert (asked([clip([0., 0., 0.])], least=.18)[0][0] >= .18).all()


def test_ratings_of_the_two_models_share_a_record_and_do_not_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path)
    for i in range(130):
        rows = {"focus": np.array([.06, .03], "f4"), "blocks_v1": np.ones(36, "f4")} if i % 2 else clip([.1, 0., 0.])["rows"]
        taste.capture("fox", client.KIND, rows, prompt_id=f"p{i}", keep=client.KEEP)
        taste.rate(f"p{i}", "liked" if i % 3 else "disliked")

    def sent(family):
        run = learning.PrepareRun(client.KIND, {}, taste.Handle("fox"), prompt="a fox", family=family)
        return client.prepare(run)[0], run.notes

    (on_ltx, said), (on_h3, h3_said) = sent("ltx"), sent("h3")
    assert np.shape(on_ltx["amounts"]) == (len(LEVERS), GROUPS) and said[0].startswith("65 LTX ratings")
    assert set(on_h3) >= {"prompt", "temporal"} and "65 model ratings" in h3_said[-1]
    taste.clear_kind("fox", client.KIND)
    assert not taste.Handle("fox").rows(client.KIND)


def test_the_prompt_is_kept_apart_for_each_model(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")
    learning.remember_cond("a fox", np.ones(4))
    learning.remember_cond("a fox", np.zeros(6), "ltx")
    assert learning.known_cond("a fox").size == 4 and learning.known_cond("a fox", "ltx").size == 6


def test_liked_prompts_need_to_differ_before_they_give_a_direction():
    rng = np.random.default_rng(1)
    way = np.eye(12)[3]

    def told(same):
        fixed = rng.standard_normal(12)
        return [clip([0., 0., 0.], r, cond=((fixed if same else rng.standard_normal(12)) + (0 if same else 3*r*way)).astype("f2"),
                     picture_width_v1=np.array([8])) for r in (1., -1.)*8]

    assert ltx_learn.direction(told(True)) is None
    found = ltx_learn.direction(told(False))
    assert found.shape == (8,) and found.argmax() == 3
