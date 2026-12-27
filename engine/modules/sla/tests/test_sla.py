"""SLA's plumbing on the CPU: the settings fallbacks, when it runs dense, and that a sparse answer comes back in the
layout the model expects. The kernels themselves need an NVIDIA card (rental check)."""

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.sla import core, server


def have(monkeypatch, triton=True, ck=True):
    monkeypatch.setattr(core, "triton_available", lambda: triton)
    monkeypatch.setattr(core, "ck_available", lambda: ck)


def test_without_any_kernel_the_job_fails_with_a_clear_reason(monkeypatch):
    have(monkeypatch, False, False)
    with pytest.raises(ValueError, match="Switch SLA off"):
        server.resolve({}, [])


def test_engine_and_method_fall_back_like_v5(monkeypatch):
    have(monkeypatch, triton=True, ck=False)
    notes = []
    cfg = server.resolve({"engine": "comfy_kitchen", "method": "sol-attn", "dense_steps": "1, x"}, notes)
    assert cfg["engine"] == "triton" and cfg["method"] == "sla"
    assert cfg["dense_steps"] == {0} and any("ignored x" in n for n in notes)
    have(monkeypatch, triton=False, ck=True)
    cfg = server.resolve({"engine": "triton", "method": "sol-attn"}, [])
    assert cfg["engine"] == "comfy_kitchen" and cfg["method"] == "sol-attn" and cfg["sparsity_start"] == 0.0


def install(monkeypatch, **settings):
    have(monkeypatch, triton=False, ck=True)
    hooks = RunHooks()
    sink = []
    run = ModuleRun("sla", {"enabled": True, **settings}, hooks, None, sink=sink.append)
    server.sample(run)
    return hooks, sink


def qkv(S=64, H=2, D=128, dtype=torch.bfloat16):
    return [torch.randn(1, H, S, D, dtype=dtype) for _ in range(3)]


def step(hooks, i, steps, attend_calls):
    """One model call that makes the attention calls given, returning what attention answered."""
    hooks.state.step, hooks.state.steps = i, steps
    sdpa = lambda q, k, v, info: ("dense", q)
    attend = hooks.wrap("attention", sdpa)
    return hooks.wrap("model_call", lambda x, s: [attend(*a, {"layout": None}) for a in attend_calls])(None, None)


def test_short_inputs_and_dense_steps_run_full_attention(monkeypatch):
    seen = []
    monkeypatch.setattr(core, "_ck_attention", lambda st, cfg, q, k, v, *a: (seen.append(q.shape) or q, 4, 0))
    monkeypatch.setattr(core, "spans", lambda payload: (None, [], []))
    hooks, _ = install(monkeypatch, min_seq_len=32, dense_steps="1", dense_last_steps=1)
    q = qkv()
    assert step(hooks, 0, 4, [q])[0][0] == "dense"                    # step 1 is a full-attention step
    out = step(hooks, 1, 4, [q, qkv(S=16), qkv(D=64), qkv(dtype=torch.float32)])
    assert not isinstance(out[0], tuple) and all(o[0] == "dense" for o in out[1:])
    assert step(hooks, 3, 4, [q])[0][0] == "dense"                    # the last step too
    assert seen == [(1, 64, 2, 128)]                                  # the kernel sees [B, S, H, D]


def test_the_sparse_answer_comes_back_as_heads_first(monkeypatch):
    monkeypatch.setattr(core, "_ck_attention", lambda st, cfg, q, k, v, *a: (v * 2, 4, 0))
    monkeypatch.setattr(core, "spans", lambda payload: (None, [], []))
    hooks, sink = install(monkeypatch, min_seq_len=32, dense_steps="")
    q, k, v = qkv()
    out = step(hooks, 0, 1, [(q, k, v)])[0]
    assert out.shape == v.shape and torch.equal(out, v * 2)
    for fn in hooks.points["step_after"]:
        fn(0, None, None)
    assert any("1 sparse calls" in n for n in sink)


def test_a_failing_kernel_gives_way_to_full_attention_and_says_so(monkeypatch):
    def boom(*a):
        raise RuntimeError("no room")
    monkeypatch.setattr(core, "_ck_attention", boom)
    monkeypatch.setattr(core, "spans", lambda payload: (None, [], []))
    hooks, sink = install(monkeypatch, min_seq_len=32, dense_steps="")
    out = step(hooks, 0, 1, [qkv(), qkv()])
    assert all(o[0] == "dense" for o in out)
    for fn in hooks.points["step_after"]:
        fn(0, None, None)
    assert any("failed once" in n and "no room" in n for n in sink)


def test_a_kernel_that_really_failed_is_not_tried_again_in_the_run(monkeypatch):
    calls = []

    def boom(*a):
        calls.append(1)
        raise RuntimeError("no room")
    monkeypatch.setattr(core, "_ck_attention", boom)
    monkeypatch.setattr(core, "spans", lambda payload: (None, [], []))
    hooks, _sink = install(monkeypatch, min_seq_len=32, dense_steps="")
    step(hooks, 0, 2, [qkv(), qkv()])
    tried = len(calls)
    out = step(hooks, 1, 2, [qkv(), qkv()])
    assert tried >= 1 and len(calls) == tried and all(o[0] == "dense" for o in out)


def test_one_out_of_memory_is_retried_and_does_not_make_the_run_dense(monkeypatch):
    import torch
    calls = []
    real = core._ck_attention

    def once(*a):
        calls.append(1)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("workspace")
        return real(*a)
    monkeypatch.setattr(core, "_ck_attention", once)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(core, "spans", lambda payload: (None, [], []))
    hooks, sink = install(monkeypatch, min_seq_len=32, dense_steps="")
    out = step(hooks, 0, 1, [qkv(), qkv()])
    assert len(calls) >= 3 and out[0][0] != "dense"


def test_h3_passes_attention_and_block_hooks_into_the_model():
    from engine.models.h3 import dit
    import inspect
    params = inspect.signature(dit.MiniMaxH3.forward if hasattr(dit, "MiniMaxH3") else
                               next(c for c in vars(dit).values() if inspect.isclass(c) and "_run_blocks" in vars(c)).forward).parameters
    assert "attend" in params and "block" in params


def test_weighted_words_and_a_window_run_full_attention(monkeypatch):
    monkeypatch.setattr(core, "_ck_attention", lambda st, cfg, q, k, v, *a: (v * 2, 4, 0))
    monkeypatch.setattr(core, "spans", lambda payload: (None, [], []))
    hooks, _ = install(monkeypatch, min_seq_len=32, dense_steps="")
    q, k, v = qkv()
    hooks.state.step, hooks.state.steps = 0, 1
    asked = []
    attend = hooks.wrap("attention", lambda q, k, v, info=None: asked.append(info) or q)
    call = lambda **extra: hooks.wrap("model_call", lambda x, s: attend(q, k, v, {"layout": None, **extra}))(None, None)
    call()
    assert not asked
    call(windowed=True)
    assert len(asked) == 1
    assert call(key_bias=torch.zeros(1, 1, 1, 64, dtype=q.dtype)).shape == v.shape and len(asked) == 1


def test_the_log_names_the_real_reason_when_nothing_was_sparsified():
    import types
    import torch
    from engine.modules.sla import server
    notes = []
    st = {"dense": 0, "calls": 0, "dense_now": True, "spans": None, "layer": 0, "failed": None, "history": {}}
    cfg = {"block_size": 64, "references": "heavy", "min_seq_len": 0, "engine": "comfy_kitchen"}
    attend = server.make_attention(st, cfg, types.SimpleNamespace(payload=None))
    q = torch.zeros(1, 2, 8, server.core.H3_HEAD_DIM, dtype=torch.bfloat16)
    attend(lambda *a: None, q, q, q, {})
    st["dense_now"] = False
    attend(lambda *a: None, q.float(), q.float(), q.float(), {})
    server._summary(types.SimpleNamespace(note=notes.append), st, cfg, None)
    assert "1 on a step set to full attention" in notes[0] and "1 of a shape or number format" in notes[0] and "0 tokens" not in notes[0]


def test_stabilize_motion_starts_over_when_the_prompt_changes_length(monkeypatch):
    """Ideas and other prompt changes during a run give a sequence of another length: block numbers from the last step no longer exist."""
    import sys
    import types
    import importlib
    from engine.modules.sla import server
    triton, language = types.ModuleType("triton"), types.ModuleType("triton.language")      # no Triton on a CPU: the table is built in PyTorch
    triton.jit, triton.language, language.constexpr = (lambda f: f), language, int
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    monkeypatch.setitem(sys.modules, "engine.modules.sla.block_map", None)       # so that the stand-in import is forgotten afterwards
    monkeypatch.delitem(sys.modules, "engine.modules.sla.block_map")
    block_map = importlib.import_module("engine.modules.sla.block_map")
    monkeypatch.setattr(block_map, "mean_pool", core._mean_pool_torch)
    kernel = types.ModuleType("engine.modules.sla.kernel")
    kernel.block_sparse_attention = lambda q, k, v, lut, *a: v
    monkeypatch.setitem(sys.modules, kernel.__name__, kernel)
    st = server.new_state()
    cfg = {"block_size": 64, "references": "off", "min_seq_len": 0, "engine": "triton", "stabilize_motion": True,
           "sparsity_ratio": 0.0, "protect_audio": True}
    rs = types.SimpleNamespace(payload={})
    attend = server.make_attention(st, cfg, rs)
    torch.manual_seed(0)
    for text in (128, 64, 128):                    # the same number of picture blocks each time, fewer blocks in all for the middle one
        layout = types.SimpleNamespace(segments=[(0, text, "text"), (text, text + 640, "video")])
        q = torch.randn(1, 2, text + 640, core.H3_HEAD_DIM, dtype=torch.bfloat16)
        st["layer"], st["spans"] = 0, None
        attend(lambda *a: a[2], q, q, q, {"layout": layout})
        assert st["failed"] is None
    assert st["calls"] == 3


def test_the_sound_rows_stay_in_every_choice():
    """Steering's pull to the sound turns the picture's rows toward them: skipped sound would make it a pull to nothing."""
    import types
    layout = types.SimpleNamespace(segments=[(0, 128, "text"), (128, 192, "ref_img"), (192, 320, "audio"), (320, 960, "video")])
    video, keep, _refs = core.spans({"layout": layout, "text_token_tags": None})
    assert video == 320 and (192, 320) in keep and {3, 4} <= {b for a, z in core.block_ranges(keep, 64, 15) for b in range(a, z)}
