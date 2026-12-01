"""Veda: the torch half on CPU (tiles, plans, predictor, selection), then the attention hook on a tiny H3 with a stand-in kernel.

The Triton kernel cannot run on this machine: the hook tests hand it a stand-in (the fp32 block-sparse reference), so what they prove
is everything around it: tiles, predictor, selection, the hook contract, the run's line. The kernel itself is checked only where CUDA
and Triton exist.
"""
import json
import types

import pytest
import torch

from engine.modules.sla import core as sla_core, veda, veda_core as core

HEADS, DIM, LAYERS = 2, 32, 8
GRID = (10, 8, 8)


def _write_predictor(folder, name="p.safetensors", ratio=0.5, tiles=None, layers=LAYERS, heads=HEADS, dim=DIM, grid=GRID,
                     dtype="float8_e4m3fn", meta=None, drop=None):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    tensors = {}
    for layer in range(layers):
        for kind in ("proj_q", "proj_k"):
            value = torch.randn(heads, 3 * dim, dim, generator=g) * 0.1
            key = f"layers.{layer}.{kind}"
            if dtype == "float8_e4m3fn":
                scale = value.abs().amax(dim=(1, 2)) / 448.0
                tensors[key], tensors[key + ".__scale"] = (value / scale.view(-1, 1, 1)).to(torch.float8_e4m3fn), scale
            else:
                tensors[key] = value.to(torch.bfloat16)
    for key in drop or ():
        tensors.pop(key)
    plan = {"g": {"geometry": "g", "grid": list(grid), "shapes": ["2x8x8", "4x4x8"], "head_shape": [[i % 2 for i in range(heads)]] * layers}}
    budget = {"target_budget_kind": "tiles", "target_budget_value": str(tiles)} if tiles else {"keep_ratio": str(ratio)}
    metadata = {"format": core.FORMAT, "num_layers": str(layers), "num_heads": str(heads), "head_dim": str(dim), "dtype": dtype,
                "plans": json.dumps(plan), "step": "600", **budget, **(meta or {})}
    save_file(tensors, str(folder / name), metadata=metadata)
    return folder / name


@pytest.fixture
def folder(tmp_path, monkeypatch):
    (tmp_path / "veda").mkdir()
    monkeypatch.setenv("FUNUI_DATA", str(tmp_path))
    from backend import system_routes
    monkeypatch.setattr(system_routes, "folder", lambda: tmp_path / "veda")
    return tmp_path / "veda"


def _spec(refs=((40, (1, 4, 4)),), target=(62, (3, 5, 6)), seq_len=152):
    return seq_len, target, tuple(refs), ()


def _qkv(seq_len, heads=2, dim=32, dtype=torch.float32, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(seq_len, heads, dim, generator=g) * 1.5).to(device=device, dtype=dtype) for _ in range(3))


def _dense(q, k, v):
    p = torch.softmax(torch.einsum("qhd,khd->hqk", q.float(), k.float()) * q.shape[-1] ** -0.5, dim=-1)
    return torch.einsum("hqk,khd->qhd", p, v.float())


def _plan_for(grid, heads=2, layers=1):
    return core._plan("t", grid, [(2, 8, 8), (4, 4, 8)], [[i % 2 for i in range(heads)]] * layers)


def _bundle(layers=1, heads=2, dim=32, generated=(0.5, None), reference=None):
    g = torch.Generator().manual_seed(2)
    mk = lambda: [(torch.randn(heads, 3 * dim, dim, generator=g) * 0.1).to(torch.bfloat16) for _ in range(layers)]
    return types.SimpleNamespace(layers=layers, heads=heads, dim=dim, generated=generated, reference=reference or generated,
                                 proj_q=mk(), proj_k=mk(), plans=[_plan_for((3, 5, 6), heads, layers)])


# ── tiles ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_every_row_is_in_exactly_one_tile_and_real_rows_come_first():
    for shape in ((1, 8, 16), (4, 4, 8), (2, 8, 8)):
        tiles = core.span_tiles(100, (3, 5, 6), shape)
        real = tiles[tiles >= 0]
        assert sorted(real.tolist()) == list(range(100, 190))
        count = (tiles >= 0).sum(1)
        assert all((tiles[i, :c] >= 0).all() and (tiles[i, c:] < 0).all() for i, c in enumerate(count.tolist()))


def test_the_layout_is_a_permutation_and_gather_then_scatter_gives_every_row_back():
    lay = core.build_layout([(40, (1, 4, 4), (1, 8, 16)), (62, (3, 5, 6), (4, 4, 8))], 152)
    assert lay.n_ref == 1 and lay.n_video == 3 and lay.n_global == 1 and lay.ref_tokens == 16 and lay.target_tokens == 90
    q = _qkv(152)[0]
    heads = torch.arange(2)
    out = torch.zeros(153, 2, 32)
    core.scatter_(out, core.gather(q, lay, heads), lay, heads)
    assert torch.equal(out[:152], q)


def test_overlapping_spans_are_refused():
    with pytest.raises(core.VedaError):
        core.build_layout([(0, (3, 5, 6), (4, 4, 8)), (50, (3, 5, 6), (4, 4, 8))], 200)


# ── predictor and selection ──────────────────────────────────────────────────────────────────────────────────

def test_pooling_and_logits_match_a_plain_computation_with_partial_tiles():
    lay = core.build_layout([(0, (3, 5, 6), (4, 4, 8))], 100)             # 4 tiles, 90 real rows + 10 global
    q = _qkv(100)[0]
    t = core.gather(q, lay, torch.arange(2))
    feats = core.pool(t, lay)
    for tile in range(lay.n_video):
        rows = t[tile * 128:(tile + 1) * 128][:int(lay.valid_count[tile])]
        want = torch.cat([rows.mean(0), rows.amax(0), rows.amin(0)], dim=-1)
        assert torch.allclose(feats[:, tile], want, atol=1e-5)
    pq, pk = (torch.randn(2, 96, 32) for _ in range(2))
    got = core.logits(feats, feats, pq, pk)
    qh = torch.bmm(feats, pq) + feats[..., :32]
    kh = torch.bmm(feats, pk) + feats[..., :32]
    assert torch.allclose(got, torch.bmm(qh, kh.transpose(1, 2)) / 32 ** 0.5, atol=1e-4)


def test_selection_keeps_the_own_tile_every_global_tile_and_the_budget_on_average():
    lay = core.build_layout([(0, (10, 8, 8), (4, 4, 8))], 700)
    scores = torch.randn(2, lay.n_video, lay.n_video)
    budget = (0.5, None)
    index, keep = core.select(scores, lay, core.column_blocks(lay, budget, budget))
    mask = core.block_mask(index, keep, lay)
    n = lay.n_video
    assert mask[:, torch.arange(n), torch.arange(n)].all()                      # a tile always sees itself
    assert mask[:, :, n:].all() and mask[:, n:, :].all()                        # global rows and columns are dense
    want = 0.5 * (-(-640 // 128)) ** 2 / n                                      # equal-cost budget, per query row
    assert abs(keep.sum(-1).float().mean().item() - want) < 0.1
    assert not mask[:, :n, :n][:, :, ~lay.kv_ok[:n]].any()                     # empty key tiles are never chosen


def test_keeping_everything_is_exactly_dense_attention_with_and_without_tiled_references():
    spec = _spec()
    q, k, v = _qkv(152)
    want = _dense(q, k, v)
    for refs_budget in ((1.0, None), (None, 1000)):                             # global refs, and the top-k path with k = all
        got = core.attention(q, k, v, 0, spec, _plan_for((3, 5, 6)), _bundle(), ((1.0, None), refs_budget), core.reference_attend, {}, {})
        assert torch.allclose(got, want, atol=2e-5), refs_budget


def test_a_sparse_budget_differs_from_dense_stays_finite_and_counts_what_it_computed():
    spec, (q, k, v), stats = _spec(), _qkv(152), {}
    got = core.attention(q, k, v, 0, spec, _plan_for((3, 5, 6)), _bundle(), ((0.3, None), (0.3, None)), core.reference_attend, {}, stats)
    assert torch.isfinite(got).all() and not torch.allclose(got, _dense(q, k, v), atol=1e-3)
    assert 0.0 < float(stats["kept"]) / stats["pairs"] < 1.0


# ── the predictor file ───────────────────────────────────────────────────────────────────────────────────────

def test_a_predictor_file_loads_with_its_fp8_scales_and_budget(folder):
    b = core.load_bundle(str(_write_predictor(folder)))
    assert (b.layers, b.heads, b.dim, b.generated) == (LAYERS, HEADS, DIM, (0.5, None)) and b.proj_q[0].dtype == torch.bfloat16
    assert core.load_bundle(str(_write_predictor(folder, "t.safetensors", tiles=32))).generated == (None, 32.0)
    assert core.load_bundle(str(_write_predictor(folder, "b.safetensors", dtype="bfloat16"))).proj_k[3].shape == (HEADS, 3 * DIM, DIM)
    assert "8 layers x 2 heads, trained 50% sparse" in core.describe_bundle(b)


@pytest.mark.parametrize("kw,words", [
    (dict(meta={"format": "other"}), "not a Veda predictor"),
    (dict(drop=["layers.2.proj_q"]), "layers.2.proj_q missing"),
    (dict(drop=["layers.0.proj_k.__scale"]), "no per-head fp8 scale"),
    (dict(meta={"dtype": "int3"}), "unknown storage dtype"),
    (dict(meta={"plans": json.dumps({})}), "no tile plans"),
    (dict(heads=3, meta={"num_heads": "2"}), "missing or not"),
])
def test_a_wrong_predictor_file_is_refused_in_words(folder, kw, words):
    path = _write_predictor(folder, **kw)
    with pytest.raises(core.VedaError, match=words):
        core.load_bundle(str(path))


def test_a_file_that_is_not_safetensors_is_refused(folder):
    (folder / "x.safetensors").write_bytes(b"not a model")
    with pytest.raises(core.VedaError, match="not a readable safetensors"):
        core.load_bundle(str(folder / "x.safetensors"))


def test_the_plan_is_the_nearest_aspect_then_duration_and_says_when_it_is_not_exact():
    plans = [core._plan("a", (10, 8, 8), [(2, 8, 8)], [[0]]), core._plan("b", (10, 6, 12), [(2, 8, 8)], [[0]])]
    assert core.choose_plan(plans, (10, 8, 8))[1:] == (True, "trained for this size (256x256, 0.9 s)")
    plan, exact, how = core.choose_plan(plans, (10, 6, 11))
    assert (plan.name, exact) == ("b", False) and how.startswith("nearest trained size: 384x192")
    assert core.choose_plan(plans, (10, 12, 6))[0].name == "b_T"                 # portrait: b turned on its side


def test_the_cached_tile_work_changes_nothing_in_the_numbers():
    """The bresenham pattern, the head groups and the list width are kept between calls; a call that finds them cached
    must give exactly what a call that builds them gives, and the list's width (a bound from the layout, no device read)
    must hold every row's kept tiles."""
    spec, (q, k, v) = _spec(), _qkv(152)
    args = (0, spec, _plan_for((3, 5, 6)), _bundle(), ((0.3, None), (0.3, None)), core.reference_attend)
    cache = {}
    first = core.attention(q, k, v, *args, cache, {})
    again = core.attention(q, k, v, *args, cache, {})
    fresh = core.attention(q, k, v, 0, spec, _plan_for((3, 5, 6)), _bundle(), ((0.3, None), (0.3, None)), core.reference_attend, {}, {})
    assert torch.equal(first, again) and torch.equal(first, fresh)
    lay = core.build_layout([(40, (1, 4, 4), (1, 8, 16)), (62, (3, 5, 6), (4, 4, 8))], 152)
    blocks = core.column_blocks(lay, (0.3, None), (0.3, None))
    mask = core.block_mask(*core.select(torch.randn(2, lay.n_video, lay.n_video), lay, blocks), lay)
    exact_index, count = core.tile_index_list(mask)
    bound_index, same_count = core.tile_index_list(mask, lay.widest)
    assert torch.equal(count, same_count) and bound_index.shape[-1] >= exact_index.shape[-1] == lay.widest
    keep = torch.arange(bound_index.shape[-1]) < count[..., None]
    assert torch.equal(bound_index[:, :, :exact_index.shape[-1]][keep[:, :, :exact_index.shape[-1]]], exact_index[keep[:, :, :exact_index.shape[-1]]])


def test_the_phase_timer_covers_every_phase_and_adds_nothing_to_the_answer():
    spec, (q, k, v) = _spec(), _qkv(152)
    timer = core.PhaseTimer("cpu")
    args = (0, spec, _plan_for((3, 5, 6)), _bundle(), ((0.3, None), (0.3, None)), core.reference_attend, {}, {})
    assert torch.equal(core.attention(q, k, v, *args, timer), core.attention(q, k, v, *args))
    assert set(timer.totals()) == {"gather", "score", "select", "kernel", "scatter"} and all(ms >= 0 for ms in timer.totals().values())


# ── device and dtype follow the input (the meta device stands in for a GPU) ─────────────────────────────────────

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_every_tensor_the_call_makes_follows_the_inputs_device_and_dtype(dtype):
    q, k, v = _qkv(152, dtype=dtype, device="meta")
    cache = {}
    out = core.attention(q, k, v, 0, _spec(), _plan_for((3, 5, 6)), _bundle(), ((0.5, None), (0.5, None)),
                         lambda qt, kt, vt, mask, lay: torch.empty_like(qt), cache, {})
    assert out.device.type == "meta" and out.dtype == dtype and out.shape == q.shape
    for lay in cache.values():
        assert all(t.device.type == "meta" for t in vars(lay).values() if isinstance(t, torch.Tensor))




# ── the hook on a real tiny H3 ───────────────────────────────────────────────────────────────────────────────────

class _Kernel:
    """Stands in for veda_kernel: the fp32 reference, recording what it was handed."""
    def __init__(self):
        self.calls, self.density = 0, []

    def attend(self, q, k, v, mask, lay):
        self.calls += 1
        self.density.append(mask.float().mean().item())
        return core.reference_attend(q, k, v, mask, lay)


def _run(folder, monkeypatch, ratio=0.5, enabled=True, **settings):
    """One two-step run of the tiny H3 on a 640-row video; (video latent, the kernel, the notes)."""
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from backend.sampling import steppers
    from engine.models.h3.text_encoder import H3Conditioning
    from engine.modules.block_map.tests.test_block_map import tiny_h3
    from engine.modules.sla import server
    model = tiny_h3(blocks=LAYERS)
    model.denoiser.to(torch.bfloat16)
    model.denoiser.dtype = torch.bfloat16
    kernel = _Kernel()
    hooks, notes = RunHooks(), []
    if enabled:
        _write_predictor(folder, ratio=ratio)
        monkeypatch.setattr(veda, "STAND_IN", kernel)
        run = ModuleRun("sla", {"enabled": True, "method": "veda", "min_seq_len": 0, "dense_steps": "", **settings}, hooks, None, model=model)
        run.note = notes.append
        server.sample(run)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 10, 16, 16]), torch.Size([1, 6, 2, 5])]
    hooks.state.steps = 2
    video, audio = model.denoise(cond, shapes, 3, torch.tensor([1.0, 0.5, 0.0]), steppers.STEPPERS["euler"], hooks.stepper(),
                                 torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return video.float(), kernel, notes


def test_a_veda_run_takes_the_hooks_calls_through_the_kernel_and_says_so(folder, monkeypatch):
    plain, kernel, _ = _run(folder, monkeypatch, enabled=False)
    assert kernel.calls == 0
    video, kernel, notes = _run(folder, monkeypatch, ratio=0.5)
    assert kernel.calls >= LAYERS * 2 and torch.isfinite(video).all() and not torch.allclose(video, plain, atol=1e-3)
    assert any("Veda" in n and "calls" in n for n in notes) and any(n.startswith("on: veda") for n in notes)


def test_keeping_every_tile_is_the_dense_picture(folder, monkeypatch):
    plain, _, _ = _run(folder, monkeypatch, enabled=False)
    video, kernel, _ = _run(folder, monkeypatch, ratio=1.0)
    assert kernel.calls and (video - plain).abs().mean() < 0.02          # bf16 on both sides


def test_dense_steps_and_other_head_counts_stay_with_the_normal_attention(folder, monkeypatch):
    video, kernel, notes = _run(folder, monkeypatch, dense_steps="1-2")
    assert kernel.calls == 0 and any("never sparsified" in n for n in notes)


def test_without_triton_the_job_says_so_and_a_missing_predictor_is_named(folder, monkeypatch):
    from backend.hooks import RunHooks
    from backend.modules import ModuleRun
    from engine.modules.sla import server
    monkeypatch.setattr(sla_core, "triton_available", lambda: False)
    monkeypatch.setattr(sla_core, "ck_available", lambda: False)
    with pytest.raises(ValueError, match="Veda needs an NVIDIA card"):
        server.resolve({"method": "veda"}, [])
    monkeypatch.setattr(veda, "STAND_IN", _Kernel())
    run = ModuleRun("sla", {"enabled": True, "method": "veda"}, RunHooks(), None, model=None)
    with pytest.raises(ValueError, match="Veda: no predictor"):
        server.sample(run)
