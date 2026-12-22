"""Coarse-to-Sparse (C2S) and SPEED's spectral hand-over: the maths against the papers' own statements, and H3 running a grid per step."""

import math
import types

import pytest

torch = pytest.importorskip("torch")

from backend.sampling import steppers
from engine.models.h3 import dit
from engine.models.h3 import sampling as S
from engine.models.h3 import server as h3
from engine.modules.two_stage import c2s
from engine.modules.two_stage import window as W
from engine.modules.two_stage.server import Stages


@pytest.fixture(autouse=True)
def own_data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("FUNUI_DATA", str(tmp_path))


def test_dct_is_orthonormal_and_inverts():
    x = torch.randn(2, 3, 5, 6, 7, dtype=torch.float64)
    c = c2s.dct3(x)
    assert torch.allclose(c2s.idct3(c), x, atol=1e-10)
    assert math.isclose(float(c.pow(2).sum()), float(x.pow(2).sum()), rel_tol=1e-9)


def test_expansion_of_a_clean_band_limited_signal_is_exact():
    """At t = 0 the hand-over is the band-limited enlargement: a big signal with only low frequencies, cut down to the small grid, comes back."""
    big = torch.zeros(1, 2, 6, 8, 10, dtype=torch.float64)
    big[..., :3, :4, :5] = torch.randn(1, 2, 3, 4, 5, dtype=torch.float64)
    full = c2s.idct3(big)
    r = math.sqrt((6 * 8 * 10) / (3 * 4 * 5))
    small = c2s.idct3(big[..., :3, :4, :5] / r)                  # the same picture on the small grid (coefficients r times smaller)
    grown, t_new = c2s.expand(small, (6, 8, 10), 0.0)
    assert t_new == 0.0 and torch.allclose(grown.double(), full, atol=1e-9)


def test_expanded_state_is_a_flow_matching_state_at_the_aligned_time():
    """SPEED A.2: after the expansion and rescale, state = (1 - t~) x0_big + t~ noise with unit noise, at t~ = r t / (1 + (r - 1) t)."""
    g = torch.Generator().manual_seed(0)
    n, t = 4000, 0.6
    coef_small = torch.randn(n, 1, 2, 4, 4, generator=g, dtype=torch.float64)
    r = math.sqrt((4 * 8 * 8) / (2 * 4 * 4))
    big = torch.zeros(n, 1, 4, 8, 8, dtype=torch.float64)
    big[..., :2, :4, :4] = coef_small * r
    x0_big = c2s.idct3(big)
    x0_small = c2s.idct3(coef_small)
    xt = (1 - t) * x0_small + t * torch.randn(x0_small.shape, generator=g, dtype=torch.float64)
    grown, t_new = c2s.expand(xt, (4, 8, 8), t, g)
    assert math.isclose(t_new, r * t / (1 + (r - 1) * t))
    left = grown.double() - (1 - t_new) * x0_big
    assert abs(float(left.std()) - t_new) < 0.02 * t_new
    assert abs(float(left.mean())) < 0.01


def test_renoise_reaches_the_new_level():
    g = torch.Generator().manual_seed(1)
    x0 = torch.randn(200000, generator=g, dtype=torch.float64)
    t, t2 = 0.3, 0.5
    xt = (1 - t) * x0 + t * torch.randn(x0.shape, generator=g, dtype=torch.float64)
    out = c2s.renoise(xt, t, t2, g)
    left = out - (1 - t2) * x0
    assert abs(float(left.std()) - t2) < 0.01


def test_power_law_fit_finds_a_synthetic_spectrum():
    g = torch.Generator().manual_seed(2)
    h = w = 64
    radius = c2s._radial(h, w).clamp(min=1.0)
    amp = (100.0 * radius ** -2.0).sqrt()
    vid = torch.fft.ifft2(torch.randn(8, 16, h, w, generator=g, dtype=torch.complex64) * amp, norm="ortho").real * math.sqrt(2)
    (fs, ps), (ft, pt) = c2s.spectra(vid)
    A, beta = c2s.fit_power_law(fs, ps)
    assert abs(beta - 2.0) < 0.2 and 50 < A < 200
    assert len(ft) == 8


def test_running_fit_is_kept_and_carried_to_other_grids():
    assert c2s.fitted()["runs"] == 0 and c2s.fitted()["A_sp"] == c2s.WAN_VIDEO["A_sp"]
    g = torch.Generator().manual_seed(3)
    vid = torch.randn(1, 4, 8, 40, 40, generator=g)
    c2s.remember(vid)
    c2s.remember(vid)
    got = c2s.fitted()
    assert got["runs"] == 2 and got["runs_sp"] == 2 and got["beta_sp"] < 0.5           # white noise: a flat spectrum
    carried = c2s.for_grid(got, 80, 80, 91)
    assert math.isclose(carried["A_sp"], got["A_sp"] * 4)


def test_coarse_schedule_grows_and_ends_full():
    sig = torch.tensor([1.0, 0.99, 0.97, 0.94, 0.88, 0.72, 0.4, 0.2, 0.0])
    grids = c2s.plan(sig, 40, 40, 91, c2s.WAN_VIDEO, 0.005, 0.5, 0.5, True)
    assert grids[0] == (46, 20, 20) and grids[-1] == (91, 40, 40)
    assert all(all(a <= b for a, b in zip(p, q)) for p, q in zip(grids, grids[1:]))
    assert all(g[0] == 91 for g in c2s.plan(sig, 40, 40, 91, c2s.WAN_VIDEO, 0.005, 0.5, 0.5, False))
    larger = c2s.plan(sig, 40, 40, 91, c2s.WAN_VIDEO, 0.05, 0.5, 0.5, True)            # a looser tolerance keeps small grids longer
    assert sum(g[1] for g in larger) <= sum(g[1] for g in grids)


def test_activation_and_resolved_frequency_match_the_closed_forms():
    A, beta, delta, eta = 1392.95, 2.5, 0.005, 0.1
    w = c2s.highest_active(0.9, A, beta, delta, 1e6)
    assert math.isclose(c2s.activation_time(A * w ** -beta, delta), 0.9, rel_tol=1e-6)
    t = 0.5
    sigma = t / (1 - t)
    assert math.isclose(c2s.resolved(t, A, beta, eta), (A * eta / (sigma ** 2 * (1 - eta))) ** (1 / beta))
    assert c2s.window(0.99, A, beta, eta, 20, 10) == 20 and c2s.window(0.2, A, beta, eta, 20, 10) == 10


def test_window_mask_is_natten_like_and_leaves_other_rows_whole():
    layout = dit.PackedLayout(3, 3, 8, 8, 2)                 # text 3, audio 4 rows, video 3 x 4 x 4 tokens
    coords = W.picture_coords(layout, torch.device("cpu"))
    mask = W.dense_mask(coords, (3, 4, 4), (1, 2, 2))
    pic = coords[:, 0] >= 0
    assert bool(mask[~pic].all()) and bool(mask[:, ~pic].all())
    per_query = mask[pic][:, pic].sum(1)
    assert bool((per_query == 4).all())                       # always a 1 x 2 x 2 window, shifted inwards at the edges
    assert bool(W.dense_mask(coords, (3, 4, 4), (3, 4, 4)).all())
    q = torch.randn(1, 2, layout.seq_len, 8)
    k, v = torch.randn_like(q), torch.randn_like(q)
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
    assert torch.allclose(W.attend(q, k, v, layout, (1, 2, 2)), want, atol=1e-6)


def test_coarse_frames_keep_the_clips_timeline():
    full = dit.PackedLayout(2, 9, 4, 4, 3)
    coarse = dit.PackedLayout(2, 5, 4, 4, 3, full_t=9)
    seg = lambda lay: next((a, b) for a, b, k in lay.segments if k == "video")
    ft = full.position_ids[seg(full)[0]:seg(full)[1], 0].unique()
    ct = coarse.position_ids[seg(coarse)[0]:seg(coarse)[1], 0].unique()
    assert len(ct) == 5 and float(ct[0]) >= float(ft[0]) and float(ct[-1]) <= float(ft[-1])
    assert float(ct[-1] - ct[0]) > 0.7 * float(ft[-1] - ft[0])           # spread over the clip, not squeezed into its start
    assert coarse.signature == (2, 5, 4, 4, 3) and coarse.full_t == 9


class FakeDenoiser:
    dtype = torch.float32
    sigma_shift_video = sigma_shift_audio = 1.0

    def __init__(self):
        self.calls = []

    def preprocess_text_embeds(self, t):
        return t

    def __call__(self, xv, xa, sigma, text, payload, attend=None, **kw):
        self.calls.append((tuple(xv.shape[2:]), sigma, payload.get("full_t")))
        self.attends = getattr(self, "attends", []) + [attend]
        return [torch.zeros_like(xv), torch.zeros_like(xa)]


def test_h3_runs_a_grid_per_step_and_ends_at_the_full_size():
    from backend.hooks import RunHooks
    m = object.__new__(h3.H3)
    m.denoiser, m.sampling = FakeDenoiser(), S.ModelSamplingAV()
    hooks = RunHooks()
    steps_seen = []
    hooks.add("step_after", lambda i, x, d: steps_seen.append(i))
    shapes = [torch.Size([1, 24, 9, 16, 16]), torch.Size([1, 32, 2, 9])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    notes = []
    st = Stages({"finish_by": "c2s", "c2s_delta": 0.005, "c2s_size": 0.5, "c2s_frames": True, "c2s_frames_size": 0.5, "c2s_window": True}, notes.append)
    sig = torch.tensor([1.0, 0.97, 0.9, 0.7, 0.4, 0.0])
    v, a = m.denoise(cond, shapes, 1, sig, steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
                     state=hooks.state, run_hooks=hooks, stages=st, note=notes.append)
    assert v.shape == shapes[0] and a.shape == shapes[1]
    grids = [c[0] for c in m.denoiser.calls]
    assert grids[0] == (5, 8, 8) and grids[-1] == (9, 16, 16)
    assert steps_seen == [0, 1, 2, 3, 4] and hooks.state.steps == 5
    assert all(c[2] == 9 for c in m.denoiser.calls if c[0][0] != 9)            # fewer frames know the clip's length
    sigmas = [c[1] for c in m.denoiser.calls]
    grew = [i for i in range(1, len(grids)) if grids[i] != grids[i - 1]]
    assert grew and all(sigmas[i] > float(sig[i]) for i in grew)                  # a hand-over raises the time to the aligned one
    assert any("spectral hand-overs" in n for n in notes) and any("Coarse-to-Sparse, delta" in n for n in notes)
    assert all(a is not None for a in m.denoiser.attends)                         # the window reaches the model's calls
    assert c2s.fitted()["runs"] == 0                                              # its own output never feeds its next plan


def test_the_attention_hooks_work_inside_the_window_too(monkeypatch):
    from backend.hooks import RunHooks
    layout = dit.PackedLayout(4, 9, 16, 16, 9)

    class Attending(FakeDenoiser):
        def __call__(self, xv, xa, sigma, text, payload, attend=None, **kw):
            if tuple(xv.shape[2:]) == (9, 16, 16):
                x = torch.ones(1, 1, layout.seq_len, 8)
                attend(x, x, x, {"layout": layout})
            return super().__call__(xv, xa, sigma, text, payload, attend, **kw)

    m = object.__new__(h3.H3)
    m.denoiser, m.sampling = Attending(), S.ModelSamplingAV()
    hooks, windowed, flags = RunHooks(), [], []
    monkeypatch.setattr(W, "attend", lambda q, k, v, layout, win: (windowed.append(float(q.max())), v)[1])
    hooks.add("attention", lambda call, q, k, v, info: (flags.append(bool(info.get("windowed"))), call(q * 2, k, v, info))[1])
    st = Stages({"finish_by": "c2s", "c2s_delta": 0.005, "c2s_size": 0.5, "c2s_window": True}, lambda t: None)
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    m.denoise(cond, [torch.Size([1, 24, 9, 16, 16]), torch.Size([1, 32, 2, 9])], 1, torch.tensor([1.0, 0.97, 0.9, 0.7, 0.4, 0.0]),
              steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=st, note=lambda t: None)
    assert windowed and all(x == 2.0 for x in windowed) and flags.count(True) == len(windowed)


def test_the_papers_spectrum_is_the_default_even_after_learning():
    c2s.remember(torch.randn(1, 4, 8, 40, 40, generator=torch.Generator().manual_seed(3)))
    assert c2s.fitted()["runs"] == 1
    sig = torch.tensor([1.0, 0.97, 0.9, 0.7, 0.4, 0.0])
    st = Stages({"finish_by": "c2s"}, lambda t: None)
    st.plan(sig, 48, 64, frames=9)
    assert st.spec["runs"] == 0 and st.spec["A_sp"] == c2s.WAN_VIDEO["A_sp"]
    st = Stages({"finish_by": "c2s", "c2s_spectrum": "learned"}, lambda t: None)
    st.plan(sig, 48, 64, frames=9)
    assert st.spec["runs"] == 1


def test_classic_two_stages_with_the_spectral_hand_over_starts_at_the_aligned_time():
    from backend.hooks import RunHooks
    m = object.__new__(h3.H3)
    m.denoiser, m.sampling = FakeDenoiser(), S.ModelSamplingAV()
    hooks = RunHooks()
    shapes = [torch.Size([1, 24, 2, 8, 12]), torch.Size([1, 32, 2, 5])]
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    notes = []
    st = Stages({"steps": 2, "refine_steps": 2, "size": 0.5, "resize": "spectral"}, notes.append)
    sig = torch.linspace(1, 0, 5)
    m.denoise(cond, shapes, 1, sig, steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap,
              state=hooks.state, run_hooks=hooks, stages=st, note=notes.append)
    calls = m.denoiser.calls
    assert [c[0][1:] for c in calls] == [(4, 6), (4, 6), (8, 12), (8, 12)]
    r = math.sqrt((8 * 12) / (4 * 6))
    t = float(sig[2])
    assert math.isclose(calls[2][1], r * t / (1 + (r - 1) * t), rel_tol=1e-5)
    assert any("spectral hand-over" in n for n in notes)


def test_a_wide_picture_gets_its_whole_width_while_the_noise_is_high():
    st = Stages({"finish_by": "c2s", "c2s_window": True}, lambda t: None)
    full, low = (107, 48, 64), (107, 32, 42)
    assert st.window(0.99, (107, 32, 42), full, low) == (107, 16, 21)        # nothing left out early on, on either axis
    late = st.window(0.2, full, full, low)
    assert late[1] == 16 and late[2] == 21                                     # never below the grid at the lowest size, per axis
    assert Stages({"finish_by": "c2s"}, lambda t: None).window(0.5, full, full, low) is None      # off unless asked for


def test_the_window_kernel_check_catches_a_wrong_answer():
    layout = dit.PackedLayout(3, 3, 8, 8, 2)
    coords = W.picture_coords(layout, torch.device("cpu"))
    q = torch.randn(1, 2, layout.seq_len, 8)
    k, v = torch.randn_like(q), torch.randn_like(q)
    right = W.attend(q, k, v, layout, (1, 2, 2))
    W._check(q, k, v, right, coords, (3, 4, 4), (1, 2, 2))
    with pytest.raises(RuntimeError):
        W._check(q, k, v, right + 1.0, coords, (3, 4, 4), (1, 2, 2))


def test_a_full_card_in_the_window_costs_one_call_not_the_window(monkeypatch):
    from backend.hooks import RunHooks
    layout = dit.PackedLayout(4, 9, 16, 16, 9)

    class Attending(FakeDenoiser):
        def __call__(self, xv, xa, sigma, text, payload, attend=None, **kw):
            if tuple(xv.shape[2:]) == (9, 16, 16):
                x = torch.ones(1, 1, layout.seq_len, 8)
                attend(x, x, x, {"layout": layout})
            return super().__call__(xv, xa, sigma, text, payload, attend, **kw)

    m, tries, notes = object.__new__(h3.H3), [], []
    m.denoiser, m.sampling = Attending(), S.ModelSamplingAV()

    def full(q, k, v, layout, win):
        tries.append(win)
        raise torch.OutOfMemoryError("full")
    monkeypatch.setattr(W, "attend", full)
    hooks = RunHooks()
    st = Stages({"finish_by": "c2s", "c2s_delta": 0.005, "c2s_size": 0.5, "c2s_window": True}, lambda t: None)
    cond = types.SimpleNamespace(embeds=torch.zeros(1, 4, 8), token_tags=torch.zeros(1, 4, dtype=torch.long))
    m.denoise(cond, [torch.Size([1, 24, 9, 16, 16]), torch.Size([1, 32, 2, 9])], 1, torch.tensor([1.0, 0.8, 0.5, 0.3, 0.2, 0.1, 0.0]),
              steppers.euler, hooks.stepper(), torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks, stages=st, note=notes.append)
    assert len(tries) > 1 and not any("could not run" in n for n in notes)
