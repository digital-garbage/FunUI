from types import SimpleNamespace

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import Stations, feature_modules
from backend.runner import model_families
from client import stations
from engine.modules.state_persistence import ID, server


def clip(states):
    """A clean clip of 5 x 5 patches: a changing one among stable landmarks."""
    torch.manual_seed(0)
    x = (torch.randn(1, 4, 1, 10, 10) * .5).expand(-1, -1, len(states), -1, -1).clone()
    for i, s in enumerate(states):
        x[0, :, i, 4:6, 4:6] = 2 * torch.tensor(s)[:, None, None]
    return x


def corrected(states, x=None):
    """-> (the patches, frame by frame, that are corrected)"""
    change, count, _ = server.look(clip(states) if x is None else x)
    if change is None:
        return []
    at = change[0].abs().amax(0).unfold(1, 2, 2).unfold(2, 2, 2).amax((-2, -1)).flatten().nonzero().flatten().tolist()
    assert len(at) == count
    return at


A, B, C = [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_a_reversal_gets_the_recent_look_and_everything_else_stays(dtype):
    states = [A, B, B, B, A, A, A, A]
    x = clip(states).to(dtype)
    original = x.clone()
    change, count, _ = server.look(x)
    assert count == 4 and change.dtype == dtype and change.shape == x.shape and torch.equal(x, original)
    kept = (x + change)[0, :, :, 4, 4].float()
    towards_b = ((kept - 2 * torch.tensor(A)[:, None]) * (torch.tensor(B) - torch.tensor(A))[:, None]).sum(0) / 4
    assert towards_b[1:4].tolist() == pytest.approx([1.] * 3, abs=.01)
    assert towards_b[4] > .95 and towards_b[4] > towards_b[5] > towards_b[6] > towards_b[7] > .5
    change[:, :, 4:, 4:6, 4:6] = 0
    assert not change.any()


@pytest.mark.parametrize("states", [[A] * 8, [A, A, B, B, B, B], [A, B, B, B, C],
                                    [A, B, B, B, [.7, .7, 0., 0.], A], [A, B, B, A]])
def test_no_intervention_for_first_changes_gradual_returns_or_short_clips(states):
    assert not corrected(states)


def test_a_kept_look_ends_with_the_next_change():
    assert corrected([A, B, B, B, A, A, C, C]) == [4 * 25 + 12, 5 * 25 + 12]


def test_distant_state_and_cut():
    states = [A] + [B] * 31 + [A]
    assert corrected(states) == [32 * 25 + 12]
    x = clip(states)
    x[:, :, 10] = torch.randn(1, 4, 10, 10) * 2
    assert not corrected(states, x)


def test_an_unremarkable_black_clip_is_left_alone():
    assert not corrected(None, torch.zeros(1, 4, 8, 10, 10))


def restless(frames=20, height=16, width=24):
    """A clip as the model predicts it: a scene that moves a little in every frame, brighter in the first of every five frames."""
    torch.manual_seed(3)
    scene = torch.randn(1, 24, 1, height, width)
    x = scene + .5 * torch.randn(1, 24, frames, height, width)
    x[:, :, ::5] += torch.randn(1, 24, 1, 1, 1)
    return x


def test_a_return_is_found_in_a_clip_that_is_never_still():
    x = restless()
    assert (server.reversals(server.patches(x), 8, 12)[1] > 0).float().mean() < .002
    changed = x.clone()
    changed[:, :, 6:13, 4:10, 8:14] += 1.5 * torch.randn(1, 24, 1, 6, 6)      # nine patches look different for seven frames
    found = (server.reversals(server.patches(changed), 8, 12)[1] > 0).view(20, 8, 12)
    assert found[13, 2:5, 4:7].float().mean() > .7                             # when the first look comes back
    assert not found[6, 2:5, 4:7].any()                                        # not when it goes
    found[13:, 2:5, 4:7] = False
    assert found.float().mean() < .002


def test_tracks_moving_neighbourhood():
    torch.manual_seed(1)
    scene, odd = torch.randn(9, 9, 16), torch.randn(16) * 2
    frames = torch.stack([scene.roll(i, dims=1) for i in range(5)])
    frames[1, 4, 2] = frames[2, 4, 3] = frames[3, 4, 4] = odd
    source, confidence, _ = server.reversals(frames.flatten(1, 2), 9, 9)
    end = 4 * 81 + 4 * 9 + 5
    assert confidence[end] > .9 and source[end] == end - 82


def at_step(hooks, i, x, sigma=.5):
    """What the sampler hands the model at one step, from the noisy clip x."""
    for hook in hooks.stepper()["step_before"]:
        changed = hook(i, torch.tensor(sigma), x)
        x = x if changed is None else changed
    return x


def after_step(hooks, i, seen):
    for hook in hooks.stepper()["step_after"]:
        hook(i, None, seen)


def test_switch_and_hook_order_and_scope():
    import json
    modules = feature_modules()
    caps = {"backend_version": "6.0.0", "families": {"h3": model_families()["h3"][0].to_public()},
            "modules": sorted(modules), "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
            (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}
    ui = next(m for m in stations.ui_manifest(caps)["modules"] if m["id"] == ID)
    assert not ui["settings"]["enabled"]["default"]
    slots, _ = stations.apply_inputs(stations.slots_for("h3", caps), {"prompt": {"text": "A red cup."}})
    assert ID not in [s["module"] for s in stations.plan(slots, caps)["prompt"]["plan"]]
    next(s for s in slots if s.get("hidden"))["inputs"]["settings"] = json.dumps({ID: {"enabled": True}})
    manifest = stations.plan(slots, caps)["prompt"]
    job, hooks = Stations(manifest, modules), RunHooks()
    job.join("sample", None, hooks, model=SimpleNamespace(denoiser=SimpleNamespace(blocks=range(50))), values={})
    hooks.state.steps = 8
    seen, x = clip([A, B, B, B, A]), torch.randn(1, 4, 5, 10, 10)
    change = server.look(seen)[0]
    for i in range(8):
        got = at_step(hooks, i, x, .75)
        if 3 <= i <= 6:                                                       # the share of the clip in the noisy one
            torch.testing.assert_close(got, x + .25 * change)
        else:
            assert got is x
        after_step(hooks, i, seen)
    assert any("in 4 of 500" in note for note in job.notes)
    assert at_step(hooks, 4, x) is x                                          # nothing stays for another run


def test_tiny_h3_gets_a_changed_clip_and_restores_baseline(monkeypatch):
    from backend.modules import ModuleRun
    from backend.sampling import steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3

    model = tiny_h3()
    hooks = RunHooks()
    hooks.state.steps = 8
    run = ModuleRun(ID, {}, hooks, None, model=model)
    cond = H3Conditioning(torch.randn(1, 4, 48), torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 7, 10, 10]), torch.Size([1, 6, 2, 5])]

    def generate():
        return model.denoise(cond, shapes, 3, torch.linspace(1., 0., 9), steppers.STEPPERS["euler"],
                             hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)

    baseline, _ = generate()
    server.sample(run)
    video_out, sound = generate()
    assert torch.isfinite(video_out).all() and torch.isfinite(sound).all()
    assert any("of 700 video patches" in line for line in run.notes)
    # Random weights predict no scene, so a known change stands in for a found one.
    monkeypatch.setattr(server, "look", lambda video, held=None, prefix=0: (torch.ones_like(video), 1, None))
    changed, _ = generate()
    assert torch.isfinite(changed).all() and not torch.equal(changed, baseline)
    hooks.close()
    assert torch.equal(generate()[0], baseline)


def test_memory_shortage_keeps_the_clip_and_stops_retrying(monkeypatch):
    from core.log_policy import generation_report
    hooks, notes = RunHooks(), []
    hooks.state.steps = 8
    server.sample(SimpleNamespace(hooks=hooks, note=notes.append))
    after_step(hooks, 3, clip([A, B, B, B, A]))

    def exhausted(*args):
        raise torch.OutOfMemoryError()

    monkeypatch.setattr(server, "look", exhausted)
    x = torch.randn(1, 4, 5, 10, 10)
    for i in (4, 5):
        assert at_step(hooks, i, x) is x
        after_step(hooks, i, clip([A, B, B, B, A]))
    assert len(notes) == 1 and generation_report(notes[0])


def streaming_hook():
    hooks, notes, values = RunHooks(), [], {}
    hooks.state.steps = 8
    server.sample(SimpleNamespace(hooks=hooks, note=notes.append, values=values))

    def chunk(index, states, prefix=0, cut=False):
        """-> how far the first new frame's changing patch is moved to B."""
        seen = clip(states)
        if cut:
            seen = torch.randn(seen.shape, generator=torch.Generator().manual_seed(9)) * 2
        values["stream_chunk"] = (index, prefix, len(states) - prefix)
        hooks.state.step = 3
        after_step(hooks, 3, seen)
        x = torch.zeros_like(seen)
        got = at_step(hooks, 4, x, 0.)
        assert torch.equal(got[:, :, :prefix], x[:, :, :prefix])
        hooks.state.step = 7
        after_step(hooks, 7, seen)
        values.pop("stream_chunk")
        return got[0, 1, prefix, 4, 4].item() / 2

    return chunk, values["finish_persistence"], notes


@pytest.mark.parametrize("prefix", [0, 5])
def test_long_stream_recall_survives_more_than_32_latents(prefix):
    chunk, finish, notes = streaming_hook()
    chunk(0, [A, A, B, B, B])
    for i in range(1, 11):
        assert chunk(i, [B] * (prefix + 5), prefix) == 0
    assert chunk(11, [B] * prefix + [A] * 5, prefix) == pytest.approx(1., abs=.05)
    assert not notes
    finish()
    assert len(notes) == 1 and "12 streaming chunks" in notes[0]
    assert chunk(12, [A] * 5) == 0  # even a reused hook no longer has a history


def test_overlap_cannot_manufacture_three_established_frames():
    chunk, _, _ = streaming_hook()
    chunk(0, [A, A, A, A, B])
    assert chunk(1, [B] * 5 + [A] * 5, prefix=5) == 0


@pytest.mark.parametrize("break_at", ["cut", "gap", "other run"])
def test_lost_tracks_and_unrelated_streams_do_not_inherit_appearance(break_at):
    chunk, _, _ = streaming_hook()
    chunk(0, [A, A, B, B, B])
    chunk(1, [B] * 5, cut=break_at == "cut")
    if break_at == "other run":
        chunk, _, _ = streaming_hook()
    assert chunk(3 if break_at == "gap" else 2, [A] * 5) == 0


def test_short_chunks_share_real_history_and_storage_stays_fixed():
    history = None

    def apply(states):
        nonlocal history
        _, count, history = server.look(clip(states), history)
        return count

    def storage():
        return sum(x.untyped_storage().nbytes() for x in history)

    apply([A, A, B])
    apply([B, B])
    assert apply([A, A]) == 2
    apply([A, A])
    initial = storage()
    for _ in range(20):
        apply([A, A])
    assert storage() == initial and len(history.tail) == 5


def test_late_appearance_can_establish_a_new_state_but_is_never_invented():
    chunk, _, _ = streaming_hook()
    for index in range(6):
        assert chunk(index, [A] * 5) == 0
    for index in range(6, 17):
        assert chunk(index, [B] * 5) == 0
    assert chunk(17, [A] * 5) == pytest.approx(1., abs=.05)
