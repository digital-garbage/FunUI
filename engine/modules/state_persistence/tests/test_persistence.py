from types import SimpleNamespace

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import Stations, feature_modules
from backend.runner import model_families
from client import stations
from engine.modules.state_persistence import ID, server


def video(states, dtype=torch.float32):
    # A changed patch surrounded by stable landmarks. Text, reference and audio precede it.
    count = len(states) * 25
    layout = SimpleNamespace(signature=(2, len(states), 10, 10, 1),
                             segments=[(0, 2, "text"), (2, 5, "ref_img"), (5, 7, "audio"), (7, 7 + count, "video")])
    v = torch.zeros(1, 2, 7 + count, 4, dtype=dtype)
    v[:, :, :7, 3] = 1
    v[:, :, 7:, 2] = 1
    for i, s in enumerate(states):
        v[:, :, 7 + 25 * i + 12] = torch.tensor(s, dtype=dtype)
    return layout, v


A, B, C = [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_reversal_reads_recent_state_and_leaves_every_other_row_alone(dtype):
    layout, v = video([A, B, B, B, A, A, A, A], dtype)
    original = v.clone()
    out, changed, total = server.persist(v, v, layout, .16)
    assert total == 200 and changed == 3
    assert torch.equal(original, v) and torch.isfinite(out).all()
    affected = (out != original).any(dim=(0, 1, 3)).nonzero().flatten()
    assert affected.tolist() == [119, 144, 169]
    weights = out[0, 0, affected, 1].tolist()
    assert weights[0] == pytest.approx(.16, abs=.001) and weights[0] > weights[1] > weights[2] > 0


@pytest.mark.parametrize("states", [[A] * 8, [A, A, B, B, B, B], [A, B, B, B, C],
                                    [A, B, B, B, [.7, .7, 0., 0.], A], [A, B, B, A]])
def test_no_intervention_for_first_changes_gradual_returns_or_short_clips(states):
    layout, v = video(states)
    out, changed, _ = server.persist(v, v, layout, .16)
    assert out is v and not changed


def test_distant_state_and_cut():
    layout, v = video([A] + [B] * 31 + [A])
    assert server.persist(v, v, layout, .16)[1] == 1
    v[:, :, 7 + 25 * 10:7 + 25 * 11] = torch.tensor(C)
    assert server.persist(v, v, layout, .16)[1] == 0


def test_tracks_moving_neighbourhood():
    x = torch.eye(49).view(7, 7, 49)
    frames = torch.stack([x.roll(i, dims=1) for i in range(5)])
    frames[1, 3, 2] = frames[2, 3, 3] = frames[3, 3, 4] = x[0, 0]
    source, confidence = server.reversals(frames.flatten(1, 2), 7, 7)
    end = 4 * 49 + 3 * 7 + 5
    assert confidence[end] > .9 and source[end] == end - 50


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
    layout, v = video([A, B, B, B, A])
    calls = []
    attend = hooks.wrap("attention", lambda q, k, v, info: calls.append(1) or v)
    for i in range(8):
        hooks.state.step = i
        result = attend(v, v, v, {"block_index": 25, "layout": layout})
        assert (result is not v) == (3 <= i <= 6)
        for report in hooks.points["step_after"]:
            report(i, None, None)
    assert len(calls) == 8 and any("blended 4 of 500" in note for note in job.notes)
    hooks.state.step, hooks.state.probing = 4, True
    assert attend(v, v, v, {"block_index": 25, "layout": layout}) is v
    hooks.close()
    assert not hooks.has("attention")


def test_tiny_h3_delivers_patch_edits_and_restores_baseline(monkeypatch):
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
    assert any("of 1400 video patches" in line for line in run.notes)
    # Tiny random weights have no trained appearance features. Supply a known
    # reversal to the detector while keeping the model and its attention real.
    detect = server.reversals
    _, pattern = video([A, B, B, B, A, A, A])
    monkeypatch.setattr(server, "reversals", lambda x, h, w: detect(pattern[0, 0, 7:].view(7, 25, 4), h, w))
    changed, _ = generate()
    assert torch.isfinite(changed).all() and not torch.equal(changed, baseline)
    hooks.close()
    assert torch.equal(generate()[0], baseline)


def test_memory_shortage_keeps_provider_result_and_stops_retrying(monkeypatch):
    from core.log_policy import generation_report
    hooks, notes = RunHooks(), []
    hooks.state.steps, hooks.state.step = 8, 4
    server.sample(SimpleNamespace(hooks=hooks, note=notes.append, model=SimpleNamespace(denoiser=SimpleNamespace(blocks=range(50)))))
    layout, v = video([A, B, B, B, A])

    def exhausted(*args):
        raise torch.OutOfMemoryError()

    monkeypatch.setattr(server, "persist", exhausted)
    attend = hooks.wrap("attention", lambda q, k, v, info: v)
    for _ in range(2):
        assert attend(v, v, v, {"block_index": 25, "layout": layout}) is v
    assert len(notes) == 1 and generation_report(notes[0])


def streaming_hook():
    hooks, notes, values = RunHooks(), [], {}
    hooks.state.steps, hooks.state.step = 8, 4
    server.sample(SimpleNamespace(hooks=hooks, note=notes.append, values=values,
                                  model=SimpleNamespace(denoiser=SimpleNamespace(blocks=range(50)))))
    attend = hooks.wrap("attention", lambda q, k, v, info: v)

    def chunk(index, states, prefix=0, cut=False, block=25):
        layout, v = video(states)
        if cut:
            v[:, :, 7:] = torch.tensor(C)
        values["stream_chunk"] = (index, prefix, len(states) - prefix)
        result = attend(v, v, v, {"block_index": block, "layout": layout})
        hooks.points["step_after"][0](7, None, None)
        values.pop("stream_chunk")
        assert torch.equal(v[:, :, :7 + 25 * prefix], result[:, :, :7 + 25 * prefix])
        return result[0, 0, 7 + 25 * prefix + 12, 1].item()

    return chunk, values["finish_persistence"], notes


@pytest.mark.parametrize("prefix", [0, 5])
def test_long_stream_recall_survives_more_than_32_latents(prefix):
    chunk, finish, notes = streaming_hook()
    chunk(0, [A, A, B, B, B])
    for i in range(1, 11):
        chunk(i, [B] * (prefix + 5), prefix)
    assert chunk(11, [B] * prefix + [A] * 5, prefix) == pytest.approx(.16)
    assert not notes
    finish()
    assert len(notes) == 1 and "12 streaming chunks" in notes[0]
    assert chunk(12, [A] * 5) == 0  # even a reused hook no longer has a donor


def test_overlap_cannot_manufacture_three_established_frames():
    chunk, _, _ = streaming_hook()
    chunk(0, [A, A, A, A, B])
    assert chunk(1, [B] * 5 + [A] * 5, prefix=5) == 0


@pytest.mark.parametrize("break_at", ["cut", "gap", "other block", "other run"])
def test_lost_tracks_and_unrelated_streams_do_not_inherit_appearance(break_at):
    chunk, _, _ = streaming_hook()
    chunk(0, [A, A, B, B, B])
    chunk(1, [B] * 5, cut=break_at == "cut")
    if break_at == "other run":
        chunk, _, _ = streaming_hook()
    assert chunk(3 if break_at == "gap" else 2, [A] * 5, block=16 if break_at == "other block" else 25) == 0


def test_short_chunks_share_real_history_and_storage_stays_fixed():
    history = server.History()
    def apply(states):
        layout, v = video(states)
        return server.persist(v, v, layout, .16, history)[1]

    def storage():
        return sum(x.untyped_storage().nbytes() for x in (history.tail, history.anchor, history.answer))

    apply([A, B])
    apply([B, B])
    assert apply([A, A]) == 2
    initial = storage()
    for _ in range(20):
        apply([A, A])
    assert storage() == initial and len(history.tail) == 5


def test_late_appearance_can_establish_a_new_state_but_is_never_invented():
    chunk, _, _ = streaming_hook()
    for index in range(6):
        assert chunk(index, [A] * 5) == 0
    assert chunk(6, [B] * 5) == 1
    for index in range(7, 17):
        assert chunk(index, [B] * 5) == 1
    assert chunk(17, [A] * 5) == pytest.approx(.16)
