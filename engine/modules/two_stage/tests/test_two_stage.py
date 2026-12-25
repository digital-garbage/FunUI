"""Two stages: the arithmetic against v5 / ComfyUI, the H3 latent upscaler, and H3 running both stages."""

import types

import pytest

torch = pytest.importorskip("torch")

from backend.sampling import steppers
from engine.models.h3 import sampling as S
from engine.models.h3 import server as h3
from engine.modules.two_stage import latent_upscaler as LU
from engine.modules.two_stage import resize as R
from engine.modules.two_stage.server import Stages


def test_small_grid_keeps_the_shape():
    h1, w1 = R.small_grid(18, 31, 0.7)
    assert h1 % 2 == 0 and w1 % 2 == 0 and abs((w1 / h1) / (31 / 18) - 1) < 0.01      # v5's fix: never a squashed picture
    h1, w1 = R.small_grid(36, 64, 0.5)
    assert (h1, w1) == (18, 32)


def test_bislerp_matches_comfyui():
    import os
    import pathlib
    import sys
    comfy_root = pathlib.Path(os.environ.get("FUNUI_COMFYUI", "comfyui"))
    if not comfy_root.exists():
        pytest.skip("no ComfyUI checkout to compare with")
    sys.path.insert(0, str(comfy_root))
    try:
        utils = pytest.importorskip("comfy.utils")
    finally:
        sys.path.remove(str(comfy_root))
    x = torch.randn(3, 24, 9, 13)
    assert torch.allclose(R.bislerp(x, 20, 14), utils.bislerp(x, 20, 14), atol=1e-6)


def test_every_method_resizes_frames_only():
    v = torch.randn(1, 24, 3, 8, 12)
    for m in R.METHODS:
        out = R.resize_video(v, 12, 18, m)
        assert out.shape == (1, 24, 3, 12, 18), m
    flat = torch.ones(1, 2, 2, 4, 4)
    for m in ("bicubic", "mitchell", "catmull-rom", "lanczos", "bilinear", "area"):
        assert torch.allclose(R.resize_video(flat, 8, 8, m), torch.ones(1, 2, 2, 8, 8), atol=1e-5), m


def test_schedules_split_and_back_up():
    sig = torch.linspace(1, 0, 9)
    notes = []
    st = Stages({"steps": 2, "refine_steps": 3, "back_up": 0.5}, notes.append)
    p = st.plan(sig, 16, 16)
    assert len(p["first"]) == 3 and len(p["second"]) == 4 and p["cut"] == 2 and p["grid"][0] < 16
    whole = R.whole_range(sig, 5)
    assert torch.allclose(p["first"], whole[:3]) and p["second"][0] > whole[2] and p["second"][0] < whole[1]
    st = Stages({"steps": 2, "refine_steps": 3, "start_sigma": 0.9}, notes.append)
    p = st.plan(sig, 16, 16)
    assert float(p["second"][0]) < 0.9 and "not used as set" in notes[-1]
    assert isinstance(Stages({"size": 0.95, "steps": 1, "refine_steps": 1}, notes.append).plan(sig, 2, 2), str)


def test_finished_first_stage_recalculates_the_split_and_honors_a_lower_start_sigma():
    sig = torch.tensor([1.0, 0.99, 0.97, 0.94, 0.90, 0.85, 0.78, 0.68, 0.55, 0.40, 0.25, 0.12, 0.0])
    notes = []
    st = Stages({"steps": 5, "refine_steps": 3, "finish_first": True, "start_sigma": 0.6}, notes.append)

    plan = st.plan(sig, 16, 16)

    assert plan["cut"] == 5
    assert len(plan["first"]) == 6 and float(plan["first"][-1]) == 0.0
    assert len(plan["second"]) == 4
    assert abs(float(plan["second"][0]) - 0.6) < 1e-6
    assert bool((plan["second"][1:] < plan["second"][:-1]).all())
    assert not any("not used as set" in note for note in notes)


def test_finished_first_stage_can_start_below_the_original_cut_sigma():
    sig = torch.tensor([1.0, 0.96, 0.88, 0.0])
    notes = []
    st = Stages({"steps": 1, "refine_steps": 3, "finish_first": True, "start_sigma": 0.6}, notes.append)

    plan = st.plan(sig, 16, 16)

    assert abs(float(plan["second"][0]) - 0.6) < 1e-6
    assert bool((plan["second"][1:] < plan["second"][:-1]).all())
    assert not any("not used as set" in note for note in notes)


def test_h3_latent_upscaler_loads_from_its_own_weights_and_doubles():
    net = LU.H3LatentResizer3D(in_channels=24, in_blocks=2, out_blocks=2, channels=32)
    sd = {"upscaler." + k: v for k, v in net.state_dict().items()}
    assert LU.is_h3_latent_upscaler(sd)
    built = LU.from_state_dict(sd)
    assert LU.detect_config(LU.strip_prefix(sd))["in_blocks"] == 2
    x = torch.randn(1, 24, 3, 4, 6)
    out = built.funui_latent_upscale(x, scale=2.0)
    assert out.shape == (1, 24, 3, 8, 12)
    st = Stages({"resize": "upscaler"}, print, built, lambda: __import__("contextlib").nullcontext())
    assert st.enlarge(x, 7, 10).shape == (1, 24, 3, 7, 10)            # learned 2x, then trimmed to the grid


class FakeDenoiser:
    dtype = torch.float32
    sigma_shift_video = sigma_shift_audio = 1.0

    def __init__(self):
        self.calls = []

    def preprocess_text_embeds(self, t):
        return t

    def __call__(self, xv, xa, sigma, text, payload, **kw):
        self.calls.append((tuple(xv.shape), sigma))
        return [torch.zeros_like(xv), torch.zeros_like(xa)]


def h3_model():
    m = object.__new__(h3.H3)
    m.denoiser = FakeDenoiser()
    m.sampling = S.ModelSamplingAV()
    return m


def test_h3_runs_both_stages_as_one_run():
    from backend.hooks import RunHooks
    m, hooks = h3_model(), RunHooks()
    steps_seen = []
    hooks.add("step_after", lambda i, x, d: steps_seen.append((hooks.state.step, i)))
    stage_seen = []
    hooks.add("step_before", lambda i, *a: stage_seen.append(hooks.additions.current))      # a LoRA set for one stage rides on this
    shapes = [torch.Size([1, 24, 2, 8, 12]), torch.Size([1, 32, 2, 5])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    notes = []
    st = Stages({"steps": 2, "refine_steps": 2, "size": 0.5}, notes.append)
    sig = torch.linspace(1, 0, 5)
    v, a = m.denoise(cond, shapes, 1, sig, steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                     state=hooks.state, run_hooks=hooks, stages=st, note=notes.append)
    assert v.shape == shapes[0] and a.shape == shapes[1]
    sizes = [c[0][-2:] for c in m.denoiser.calls]
    assert sizes == [(4, 6), (4, 6), (8, 12), (8, 12)]
    assert [i for _s, i in steps_seen] == [0, 1, 2, 3] and hooks.state.steps == 4
    assert any("latent 4x6 instead of 8x12" in n for n in notes)
    assert stage_seen == [1, 1, 2, 2] and hooks.additions.current is None
    m2 = h3_model()                       # too few steps: one plain run, and the Log says why
    m2.denoise(cond, shapes, 1, torch.linspace(1, 0, 3), steppers.euler, hooks.stepper(), torch.device("cpu"),
               stages=Stages({"steps": 5, "refine_steps": 1, "finish_first": True}, notes.append), note=notes.append)


def test_the_first_stage_gets_its_own_smaller_reference_pictures():
    from backend.hooks import RunHooks
    seen = []

    class Recording(FakeDenoiser):
        def __call__(self, xv, xa, sigma, text, payload, **kw):
            seen.append((tuple(xv.shape[-2:]), [tuple(r["latent"].shape[-2:]) for r in payload.get("refs", [])]))
            return super().__call__(xv, xa, sigma, text, payload, **kw)

    m = object.__new__(h3.H3)
    m.denoiser, m.sampling = Recording(), S.ModelSamplingAV()
    hooks = RunHooks()
    shapes = [torch.Size([1, 24, 2, 8, 12]), torch.Size([1, 32, 2, 5])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    full = [{"kind": "image", "latent_h": 8, "latent_w": 12, "latent": torch.zeros(1, 24, 1, 8, 12)}]
    small = [{"kind": "image", "latent_h": 4, "latent_w": 6, "latent": torch.zeros(1, 24, 1, 4, 6)}]
    st = Stages({"steps": 2, "refine_steps": 2, "size": 0.5}, print)
    m.denoise(cond, shapes, 1, torch.linspace(1, 0, 5), steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
              state=hooks.state, run_hooks=hooks, stages=st, note=print, refs=full, refs_first=small)
    assert seen[0][1] == [(4, 6)] and seen[1][1] == [(4, 6)] and seen[2][1] == [(8, 12)] and seen[3][1] == [(8, 12)]
    assert st.small_ratio(8, 12) == 0.5 and Stages({"size": 0.95}, print).small_ratio(2, 2) == 1.0


def test_shrinking_reference_blocks_keeps_pictures_only_at_the_stage_size():
    from engine.models.h3 import references
    blocks = [{"kind": "image", "frames": torch.rand(1, 128, 192, 3), "latent_h": 8, "latent_w": 12},
              {"kind": "audio", "sound": torch.zeros(1, 2, 10)}]
    out = references.shrink_blocks(blocks, 0.5)
    assert len(out) == 1 and out[0]["frames"].shape[1:3] == (64, 96) and (out[0]["latent_h"], out[0]["latent_w"]) == (4, 6)


def test_the_fp4_draft_is_on_in_the_first_stage_only():
    from backend import quant
    from backend.hooks import RunHooks
    m, hooks = h3_model(), RunHooks()
    m.denoiser.fp4_draft = True
    seen = []
    hooks.add("step_before", lambda i, *a: seen.append(quant._DRAFT["on"]))
    shapes = [torch.Size([1, 24, 2, 8, 12]), torch.Size([1, 32, 2, 5])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    m.denoise(cond, shapes, 1, torch.linspace(1, 0, 5), steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
              state=hooks.state, run_hooks=hooks, stages=Stages({"steps": 2, "refine_steps": 2, "size": 0.5}, lambda t: None))
    assert seen == [True, True, False, False] and quant._DRAFT["on"] is False


def test_fp8_rot_weights_on_a_tiny_h3_keep_the_first_and_last_blocks_and_build_drafts():
    from backend.quant import FP8RotLinear, draft_stage
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    model = tiny_h3(blocks=7)
    note = h3.fp8_rot_denoiser(model.denoiser, "cpu", draft=True)
    kinds = [type(b.attn.qkv_proj).__name__ for b in model.denoiser.blocks]
    assert kinds[:2] != ["FP8RotLinear"] * 2 and kinds[2] == "FP8RotLinear" and kinds[-1] != "FP8RotLinear"
    assert model.denoiser.fp4_draft and "fp4 draft" in note
    layer = model.denoiser.blocks[2].mlp.fc1
    assert isinstance(layer, FP8RotLinear) and layer.draft is not None
    x = torch.randn(4, layer.in_features)
    with draft_stage(True):
        assert torch.isfinite(layer(x)).all()


def test_int8_fp4_weights_on_a_tiny_h3_add_fp4_copies_to_the_middle_blocks_only():
    from engine.models.h3 import server as h3
    from backend.quant import Int8RotLinear, draft_stage
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    from backend.quant import to_int8_rot
    model = tiny_h3(blocks=7)
    names = [f"blocks.{i}.{p}" for i in range(7) for p in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")]
    to_int8_rot(model.denoiser, names, 16)                          # an int8 file (the tiny widths do not split into groups of 256)
    note = h3.int8_fp4_denoiser(model.denoiser, "cpu")
    assert isinstance(model.denoiser.blocks[2].mlp.fc1, Int8RotLinear)
    drafts = [b.mlp.fc1.draft is not None for b in model.denoiser.blocks]
    assert drafts[:2] == [False, False] and drafts[2] and not drafts[-1]
    assert model.denoiser.fp4_draft and "fp4 copy" in note
    layer = model.denoiser.blocks[2].mlp.fc1
    with draft_stage(True):
        assert torch.isfinite(layer(torch.randn(4, layer.in_features))).all()


def test_few_steps_are_split_between_the_stages_not_stretched():
    import torch
    notes = []
    st = Stages({"steps": 2, "refine_steps": 2, "size": 0.7}, notes.append)
    st.values = {"few_step": True}
    sig = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    plan = st.plan(sig, 64, 64)
    assert plan["cut"] == 2 and len(plan["first"]) == 3, "the adapter's four steps: two small, two full"
    assert any("not the one the adapter was trained for" in n for n in notes)
    plain = Stages({"steps": 2, "refine_steps": 2, "size": 0.7}, notes.append)
    assert len(plain.plan(sig, 64, 64)["first"]) == 3
    st3 = Stages({"steps": 2, "refine_steps": 3, "size": 0.7}, notes.append)
    st3.values = {"few_step": True}
    assert st3.plan(sig, 64, 64)["cut"] == 2, "four steps split in the ratio 2 to 3 stay whole steps"


def test_a_stop_or_running_out_of_memory_is_not_a_refused_file():
    from engine.modules.two_stage.server import _stops
    class OutOfMemoryError(Exception):
        pass
    assert _stops(OutOfMemoryError()) and _stops(MemoryError())
    assert not _stops(ValueError("not an upscaler")) and not _stops(RuntimeError("junk file"))


def test_full_size_menus_track_the_main_h3_menus():
    from client import catalog, stations
    caps = {"families": catalog.family_decls()}
    main = {w["name"]: w for w in stations.describe(stations.SAMPLING, caps, "h3")["widgets"]}
    stage = catalog.module_decls()["two_stage"]["settings"]
    for field, option in (("sampler", "sampler2"), ("schedule", "scheduler2")):
        assert [item["value"] for item in stage[option]["options"]] == ["", *main[field]["choices"]]


@pytest.mark.parametrize("small,full", [(3, 2), (5, 3)])
def test_full_size_choices_execute_for_short_refinements(small, full):
    from backend.sampling import schedules
    from shared.samplers import H3_SAMPLERS, H3_SCHEDULERS
    ms = S.ModelSamplingAV()
    base = schedules.h3_balanced(ms, small + full)
    for name in H3_SCHEDULERS:
        notes = []
        st = Stages({"steps": small, "refine_steps": full, "scheduler2": name}, notes.append)
        tail = st.plan(base, 40, 40, ms)["second"]
        assert not notes and len(tail) == full + 1 and tail[-1] == 0 and (tail[:-1] > tail[1:]).all(), name
    for name in H3_SAMPLERS:
        st = Stages({"steps": small, "refine_steps": full, "sampler2": name}, lambda _: None)
        tail = st.plan(base, 40, 40, ms)["second"]
        stepper = st.stepper(steppers.euler)
        assert stepper is steppers.STEPPERS[name]
        seen = []
        hooks = {"sampling": ms, "seed": 5, "stage": (small, small + full, True),
                 "step_after": [lambda i, x, d: seen.append(i)]}
        out = stepper(lambda x, sigma: .1*x + .4, torch.ones(1, 1, 64), tail, hooks)
        assert torch.isfinite(out).all() and seen == list(range(full)), name


def _staged(settings, noise_edit=None, search=None, steppe=None, note=lambda text: None, steps=6):
    """A run of the tiny model -> the video noise its first call got."""
    from engine.models.h3.tests.test_parallel import tiny_model
    model = h3.H3.__new__(h3.H3)
    model.denoiser, model.sampling = tiny_model(), S.ModelSamplingAV()
    model.denoiser.probes = [{"rows": 1, "layout": 0.0, "embed": 0.0, "blocks": []}]            # what an earlier run left
    calls, real = [], model.denoiser.forward
    model.denoiser.forward = lambda v, *a, **k: (calls.append(v.clone()), real(v, *a, **k))[1]
    cond = types.SimpleNamespace(embeds=torch.randn(1, 4, 24), token_tags=torch.ones(4, dtype=torch.long))
    shapes = [torch.Size([1, 8, 7, 32, 48]), torch.Size([1, 6, 2, 10])]
    model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], {}, "cpu", note=note, noise_edit=noise_edit, seed_search=search,
                  stages=None if settings is None else Stages(settings, lambda text: None, steppe=steppe))
    return calls


@pytest.mark.parametrize("settings, steppe, small", [
    (None, None, (7, 32, 48)),
    ({"size": 0.7, "steps": 2, "refine_steps": 3}, None, (7, 24, 36)),
    ({"finish_by": "steppe"}, (None, None), (7, 16, 24)),
    ({"finish_by": "c2s", "c2s_delta": 0.005}, None, None)])
def test_a_module_edits_the_noise_at_the_size_the_run_starts_on(settings, steppe, small):
    seen = []

    def edit(parts):
        seen.append(tuple(parts[0].shape[2:]))
        return [torch.full_like(parts[0], 5.0), *parts[1:]]
    calls = _staged(settings, noise_edit=edit, steppe=steppe)
    assert len(seen) == 1 and seen[0] == tuple(calls[0].shape[2:]) and (small is None or seen[0] == small)
    assert torch.allclose(calls[0], torch.full_like(calls[0], 5.0))
    seen.clear()
    calls = _staged(settings, noise_edit=edit, steppe=steppe, search=lambda raw, edited, probe: (probe(edited(raw)), edited(raw))[1])
    assert torch.allclose(calls[1], torch.full_like(calls[1], 5.0)) and set(seen) == {tuple(calls[0].shape[2:])}       # a searched seed starts the same way


def test_the_first_call_lines_are_those_of_this_run():
    said = []
    calls = _staged({"finish_by": "c2s", "c2s_delta": 0.005}, note=said.append)
    assert sum(line.startswith("first call at") for line in said) == len({tuple(c.shape) for c in calls})


def test_the_pictures_shrink_to_the_size_steppe_draws_at():
    make = lambda **kw: Stages({"finish_by": "steppe", "size": 0.9, **kw}, lambda text: None, steppe=(None, None))      # noqa: E731
    sigmas = torch.linspace(1.0, 0.0, 7)
    for h, w in ((48, 80), (46, 80)):
        assert make().small_ratio(h, w) == make().plan(sigmas, h, w)["grid"][0] / h
    assert make(steppe_size=False).small_ratio(48, 80) == 1.0


def test_the_latent_upscaler_is_loaded_only_where_it_is_used(monkeypatch):
    from engine.modules.two_stage import server as T
    monkeypatch.setattr(T, "_load_steppe", lambda run: (types.SimpleNamespace(info={"name": "s"}), None))
    asked = []
    for finish in ("steppe", "c2s"):
        run = types.SimpleNamespace(settings={"finish_by": finish, "resize": "upscaler", "upscaler": "file"}, note=lambda text: None, values={},
                              ctx=types.SimpleNamespace(model_file=lambda sha: asked.append(sha) or "x"))
        T.sample(run)
    assert asked == [] and run.values["stages"].c2s


def test_the_log_names_what_enlarges_a_finished_first_stage_and_what_few_step_leaves_unused():
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.two_stage import server as two

    def noted(few=False, **settings):
        run = ModuleRun("two_stage", {"steps": 2, "refine_steps": 3, "resize": "spectral", **settings}, RunHooks(), None)
        run.values.update({"few_step": True} if few else {})
        two.sample(run)
        plan = run.values["stages"].plan(torch.linspace(1, 0, 5), 32, 32, S.ModelSamplingAV())
        return " ".join(run.notes), plan
    assert "enlarged by bicubic" in noted(finish_first=True)[0]
    assert "enlarged by spectral" in noted()[0]
    text, plan = noted(few=True, sampler2="euler", scheduler2="h3_balanced")
    assert "not used: Few-step brings its own" in text and "full size by" not in text
    assert torch.allclose(plan["second"][1:], torch.linspace(1, 0, 5)[plan["cut"] + 1:])      # the adapter's own levels


def test_the_steps_of_an_adapter_other_than_few_step_are_split_too():
    import torch
    notes = []
    st = Stages({"steps": 2, "refine_steps": 3, "size": 0.7}, notes.append)
    st.values = {"own_steps": "SparkStreamer"}
    sig = torch.tensor([1.0, 0.973, 0.923, 0.8, 0.0])
    plan = st.plan(sig, 64, 64)
    assert plan["cut"] == 2 and torch.equal(plan["first"], sig[:3])
    assert any("SparkStreamer is on: its 4 step(s)" in n for n in notes)


def test_both_stages_keep_the_place_of_a_chunk_on_the_timeline_and_its_pinned_pictures():
    from backend.hooks import RunHooks
    seen = []

    class Recording(FakeDenoiser):
        def __call__(self, xv, xa, sigma, text, payload, **kw):
            seen.append((payload.get("target_shift"), payload.get("fix_t"), len(payload["keyframes"])))
            return super().__call__(xv, xa, sigma, text, payload, **kw)

    m = object.__new__(h3.H3)
    m.denoiser, m.sampling, hooks = Recording(), S.ModelSamplingAV(), RunHooks()
    shapes = [torch.Size([1, 24, 2, 8, 12]), torch.Size([1, 32, 2, 5])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    m.denoise(cond, shapes, 1, torch.linspace(1, 0, 5), steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state,
              run_hooks=hooks, stages=Stages({"steps": 2, "refine_steps": 2, "size": 0.5}, print), note=print,
              keyframes=[{"index": 17, "latent": torch.zeros(1, 24, 1, 8, 12)}], layout_extra={"target_shift": 17, "fix_t": True})
    assert seen == [(17, True, 1)] * 4


def test_a_clip_that_is_not_split_takes_the_step_count_streaming_set():
    from backend.hooks import RunHooks
    m, hooks, notes = h3_model(), RunHooks(), []
    shapes = [torch.Size([1, 24, 2, 2, 2]), torch.Size([1, 32, 2, 5])]                  # too small for a smaller first stage
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    stages = Stages({"steps": 2, "refine_steps": 2, "size": 0.5}, notes.append)
    stages.unsplit = lambda sigmas: sigmas[::2]
    m.denoise(cond, shapes, 1, torch.linspace(1, 0, 5), steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state,
              run_hooks=hooks, stages=stages, note=notes.append)
    assert len(m.denoiser.calls) == 2 and any("Two stages not used this time" in n for n in notes)


@pytest.mark.parametrize("settings", [None, {"steps": 2, "refine_steps": 2, "size": 0.5}, {"steps": 2, "refine_steps": 2, "size": 0.5, "finish_first": True}])
def test_every_step_can_read_the_noise_level_it_really_ends_at(settings):
    """`stage_sigmas` is what the sampler of the stage was given: a hook that needs the end of its step (H3 corrector) looks there."""
    from backend.hooks import RunHooks
    from engine.modules.corrector.server import interval
    m, hooks, told, ends = h3_model(), RunHooks(), [], []
    hooks.add("model_call", lambda call, x, sigma, *rest: (told.append(interval(sigma, hooks.state.stage_sigmas)), call(x, sigma, *rest))[1])

    def watched(model, x, sigmas, *args, **kw):
        ends.extend(float(s) for s in sigmas[1:])
        return steppers.euler(model, x, sigmas, *args, **kw)
    m.denoise(types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long)),
              [torch.Size([1, 24, 2, 8, 12]), torch.Size([1, 32, 2, 5])], 1, hooks.schedule(torch.linspace(1, 0, 9)), watched, hooks.stepper(),
              torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=None if settings is None else Stages(settings, print), note=print)
    assert told == pytest.approx(ends) and told[-1] == 0.0
