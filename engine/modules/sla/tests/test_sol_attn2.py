"""Sol-Attn2 on the CPU: the calls that reach the graphics driver, the order of the sequence, and what a run says. That the compiled
kernels answer as the reference does is tested by FunUI itself on the first run on a card that has them (kernels.check)."""

import ctypes
import json
import types

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.sla import core, server
from engine.modules.sla.sol_attn2 import build, kernels
from engine.modules.sla.tests import sol2_on_the_cpu


def qkv(tokens, heads=2, seed=0):
    torch.manual_seed(seed)
    return [torch.randn(1, tokens, heads, 128, dtype=torch.bfloat16) for _ in range(3)]


def test_the_compiled_kernels_were_made_from_these_sources():
    made = json.loads((build.HERE / "kernels.json").read_text())
    assert made["sources"] == build.digests(build.SOURCES) and made["compiled"] == build.digests(("core.cubin", "prep.cubin"))
    for file, name in kernels.NAMES.values():
        assert name.encode() + b"\0" in (build.HERE / f"{file}.cubin").read_bytes()


class Library:
    """A graphics driver that writes down what it is asked."""

    def __init__(self, refuse=""):
        self.asked, self.names, self.launched, self.refuse = [], {}, [], refuse

    def __getattr__(self, name):
        def call(*args):
            self.asked.append(name)
            if name == self.refuse:
                return 218
            if name == "cuModuleGetFunction":
                args[0]._obj.value = len(self.names) + 1
                self.names[len(self.names) + 1] = args[2].decode()
            if name == "cuLaunchKernel":
                function, *size, _stream, pointers, _extra = args
                self.launched.append((self.names[function.value], [s.value for s in size], pointers))
            return 0
        return call


def read(pointers, kinds):
    return [ctypes.cast(p, ctypes.POINTER(k)).contents.value for p, k in zip(pointers, kinds)]


def test_the_driver_gets_every_kernel_with_its_sizes_and_arguments():
    """The numbers follow prepare() and run_core() of the .cu files; the argument sizes are those the compiled files name."""
    library, tq, tk, heads = Library(), 300, 8200, 2             # 3 query rows, 129 key blocks: two groups of 128, the last block has 8 tokens
    q, (k, v, _) = qkv(tq)[0], qkv(tk)
    read_now = []
    driver = kernels.Driver(0, library)
    start = driver.launch
    P, I = ctypes.c_void_p, ctypes.c_int

    def launch(key, grid, stream, *args, shared=0):
        start(key, grid, stream, *args, shared=shared)
        name, size, pointers = library.launched[-1]
        kinds = {"core": [], "pack_k": [P] * 4 + [I] * 4, "pack_q": [P] * 4 + [I] * 4}.get(key, [P] * 3 + [I] * 3)
        values = read(pointers, kinds) if kinds else ctypes.cast(pointers[0], ctypes.POINTER(kernels.CoreArgs)).contents
        if not kinds:
            values = {n: getattr(values, n) for n, _ in kernels.CoreArgs._fields_}
        read_now.append((key, size, values))
    driver.launch = launch
    out, words = kernels.attention(q, k, v, 1.3, prefix=100, driver=driver, stream=0)
    assert out.shape == q.shape and words.shape == (heads, 3, 5)
    assert [r[0] for r in read_now] == ["pack_k", "pack_v", "pack_q", "pack_v_centers", "core"]
    assert [r[1] for r in read_now] == [[129, 2, 1, 256, 1, 1, 0], [129, 2, 1, 256, 1, 1, 0], [6, 2, 1, 256, 1, 1, 0], [4, 2, 1, 256, 1, 1, 0],
                                        [3, 2, 1, 256, 1, 1, 52352]]
    assert [r[2][-4:] for r in read_now[:1]] == [[tk, 2, 129, 4]] and read_now[2][2][-4:] == [tq, 2, 6, 0]
    assert read_now[1][2][-3:] == [tk, 2, 129] and read_now[3][2][-3:] == [129, 2, 4] and read_now[3][2][2] is None
    core_args = read_now[4][2]
    assert [core_args[n] for n in ("tq", "tk", "h", "nq", "nb", "groups", "sink")] == [tq, tk, 2, 3, 129, 2, 2]
    assert core_args["beta"] == pytest.approx(1.3) and core_args["tail_delta"] * kernels.SL2 == pytest.approx(-3)       # 8 of 64 tokens
    assert core_args["out"] == out.data_ptr() and core_args["words"] == words.data_ptr() and core_args["basis"] is core_args["denom"] is None
    assert ctypes.sizeof(kernels.CoreArgs) == 0x80
    assert library.asked.count("cuCtxPushCurrent_v2") == library.asked.count("cuCtxPopCurrent_v2") == 3


def test_a_driver_that_refuses_is_named_and_leaves_no_context_behind():
    library = Library(refuse="cuModuleLoadData")
    with pytest.raises(RuntimeError, match="cuModuleLoadData with error 218"):
        kernels.Driver(0, library)
    assert library.asked[-1] == "cuCtxPopCurrent_v2"


@pytest.mark.parametrize("change", [lambda q, k, v: (q.float(), k, v), lambda q, k, v: (q, k[:, :50], v), lambda q, k, v: (q[..., :64], k[..., :64], v[..., :64]),
                                    lambda q, k, v: (q.transpose(1, 2).contiguous().transpose(1, 2), k, v), lambda q, k, v: (q[:, :0], k, v)])
def test_inputs_the_kernels_cannot_read_never_reach_the_card(change):
    with pytest.raises(ValueError):
        kernels.attention(*change(*qkv(128)), 1.0, driver=object(), stream=0)


def test_row_stats_are_the_average_and_spread_of_the_scores():
    q_mean, k_mean = torch.randn(2, 3, 2, 128), torch.randn(2, 9, 128)
    score = q_mean.sum(2) @ k_mean.mT
    assert torch.allclose(kernels._row_stats(q_mean, k_mean), torch.stack((score.mean(-1), score.std(-1, unbiased=False)), -1), atol=1e-4)


def test_the_reference_with_every_block_kept_is_normal_attention():
    q, k, v = qkv(200)
    every = torch.full((2, 2, 1), -1, dtype=torch.int32)
    want = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
    assert torch.allclose(kernels.reference(q, k, v, every), want, atol=1e-5)
    assert int(kernels.count_kept(torch.tensor([-1, 0, 5, -2 ** 31], dtype=torch.int32))) == 35


def test_the_check_tells_a_right_answer_from_a_wrong_one():
    cpu = torch.device("cpu")
    assert kernels.check(cpu, sol2_on_the_cpu.attention) == ""
    assert "away from the reference" in kernels.check(cpu, lambda *a, **kw: (sol2_on_the_cpu.attention(*a, **kw)[0].roll(1, 1), sol2_on_the_cpu.attention(*a, **kw)[1]))
    assert "away from the reference" in kernels.check(cpu, lambda *a, **kw: (a[0] * float("nan"), sol2_on_the_cpu.attention(*a, **kw)[1]))
    everything = lambda q, k, v, beta, prefix=0: sol2_on_the_cpu.attention(q, k, v, -100.0)
    assert "kept 100%" in kernels.check(cpu, everything)


def test_a_failed_check_names_the_first_step_that_went_wrong(monkeypatch):
    cpu = torch.device("cpu")
    right = json.loads((kernels.HERE / "kernels.json").read_text())["test"]
    sample = torch.stack(kernels._sample(cpu))
    assert kernels._digest(sample) == right["the test input"]
    assert kernels._digest(sample.roll(1, 2)) != right["the test input"]
    assert kernels._digest((sample[0], sample[1])) != kernels._digest((sample[1], sample[0]))

    def run(wrong):
        made = {name: name for name in right}
        monkeypatch.setattr(kernels, "_digest", lambda name: right[name] + (name in wrong))

        def kernel(q, k, v, beta, prefix=0, stages=None):
            out, words = sol2_on_the_cpu.attention(q, k, v, beta, prefix)
            if stages is not None:
                stages.update(made)
            return out * 3, words
        return kernels.check(cpu, kernel)
    assert run(("pack_v", "pack_q")).endswith("the first step that differs is pack_v")
    assert run(()).endswith("every step before the last is right")


def card(monkeypatch, capability=(12, 0), driver=None):
    monkeypatch.setattr(kernels, "_verdicts", {})
    monkeypatch.setattr(kernels, "_drivers", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)


def test_a_card_is_tested_once_and_a_wrong_one_is_named(monkeypatch):
    card(monkeypatch)
    asked = []
    monkeypatch.setattr(kernels, "check", lambda device: asked.append(device) or "")
    assert kernels.unavailable() == kernels.unavailable("cuda:0") == "" and len(asked) == 1
    card(monkeypatch, (10, 3))
    assert "RTX PRO 6000" in kernels.unavailable()

    def full(device):
        raise torch.OutOfMemoryError("full")
    card(monkeypatch)
    monkeypatch.setattr(kernels, "check", full)
    assert "no memory" in kernels.unavailable() and not kernels._verdicts         # asked again at the next run


@pytest.mark.parametrize("ck, runs", [(True, ("sol-attn", "comfy_kitchen")), (False, ("sla", "triton"))])
def test_another_card_runs_sol_attn_and_the_log_says_why(monkeypatch, ck, runs):
    monkeypatch.setattr(core, "triton_available", lambda: True)
    monkeypatch.setattr(core, "ck_available", lambda: ck)
    monkeypatch.setattr(kernels, "unavailable", lambda device=None: "wrong card")
    notes = []
    cfg = server.resolve({"method": "sol-attn2"}, notes)
    assert (cfg["method"], cfg["engine"]) == runs and "wrong card" in notes[0]


def installed(monkeypatch, **settings):
    monkeypatch.setattr(core, "triton_available", lambda: False)
    monkeypatch.setattr(core, "ck_available", lambda: False)                       # it needs neither
    monkeypatch.setattr(kernels, "unavailable", lambda device=None: "")
    hooks, notes = RunHooks(), []
    server.sample(ModuleRun("sla", {"enabled": True, "method": "sol-attn2", "min_seq_len": 0, "dense_steps": "", **settings}, hooks, None, sink=notes.append))
    return hooks, notes


def call(hooks, tensors, segments):
    hooks.state.step, hooks.state.steps = 0, 1
    attend = hooks.wrap("attention", lambda q, k, v, info: pytest.fail("full attention ran"))
    layout = types.SimpleNamespace(segments=segments)
    return hooks.wrap("model_call", lambda x, s: attend(*(t.transpose(1, 2) for t in tensors), {"layout": layout}))(None, None).transpose(1, 2)


# text, a picture, its sound, the video, and more sound behind it: what must stay exact is in three places
SCATTERED = [(0, 70, "text"), (70, 700, "ref_img"), (700, 800, "ref_audio"), (800, 3000, "video"), (3000, 3050, "audio")]


@pytest.mark.parametrize("references", ["off", "light", "heavy"])
@pytest.mark.parametrize("segments", [SCATTERED, [(0, 70, "text"), (70, 130, "audio"), (130, 3050, "video")]])
def test_with_nothing_skipped_every_token_gets_its_own_normal_answer(monkeypatch, references, segments):
    """Tau 0 with blocks that all score the same keeps nothing out, whatever the order the kernel saw: a token moved and not moved back would show."""
    monkeypatch.setattr(kernels, "attention", lambda q, k, v, beta, prefix=0: sol2_on_the_cpu.attention(q, k, v, -100.0, prefix))
    hooks, _ = installed(monkeypatch, references=references)
    q, k, v = qkv(3050)
    want = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
    assert torch.allclose(call(hooks, (q, k, v), segments).float(), want, atol=0.02)


@pytest.mark.parametrize("references, protect", [("off", True), ("heavy", True), ("light", True), ("off", False)])
def test_the_kernel_keeps_what_the_settings_ask_for(monkeypatch, caplog, references, protect):
    caplog.set_level("INFO")
    seen = []

    def kernel(q, k, v, beta, prefix=0):
        seen.append((k, beta, prefix))
        return sol2_on_the_cpu.attention(q, k, v, beta, prefix)
    monkeypatch.setattr(kernels, "attention", kernel)
    hooks, notes = installed(monkeypatch, references=references, protect_audio=protect, tau=1.7)
    q, k, v = qkv(3050, seed=3)
    out = call(hooks, (q, k, v), SCATTERED)
    keys, beta, prefix = seen[0]
    assert beta == 1.7
    front = keys[0, :prefix, 0]
    inside = lambda a, b: all(bool((front == row).all(-1).any()) for row in k[0, a:b:7, 0])
    assert inside(0, 70) == inside(700, 800) == inside(3000, 3050) == protect
    assert inside(70, 700) == (references == "heavy")
    assert (prefix > 0) == (protect or references != "off")
    want = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
    same = lambda a, b: torch.allclose(out[:, a:b].float(), want[:, a:b], atol=0.02)
    assert not protect or (same(0, 70) and same(700, 800) and same(3000, 3050))       # the prompt and the sound ask with normal attention
    assert not same(1000, 2900)
    for fn in hooks.points["step_after"]:
        fn(0, None, None)
    assert any("on: sol-attn2" in n and "tau=1.70" in n for n in notes)
    assert any("1 sparse calls" in n and "skipped on average" in n for n in notes)
    assert "SLA: sol-attn2, 1 sparse calls" in caplog.text              # the plain Log names what really ran


def test_keys_a_hook_added_behind_the_others_have_no_query(monkeypatch):
    monkeypatch.setattr(kernels, "attention", lambda q, k, v, beta, prefix=0: sol2_on_the_cpu.attention(q, k, v, -100.0, prefix))
    hooks, _ = installed(monkeypatch)
    q, (k, v, _) = qkv(3050)[0], qkv(3200, seed=1)
    want = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
    out = call(hooks, (q, k, v), SCATTERED)
    assert out.shape == q.shape and torch.allclose(out.float(), want, atol=0.02)


def test_the_order_is_made_once_for_a_sequence_and_again_for_another():
    state, cfg = {"order": None}, {"references": "off", "tau": 1.3}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernels, "attention", sol2_on_the_cpu.attention)
        keep = ((0, 64), (512, 640))
        core._sol2_attention(state, cfg, *qkv(1280), keep, ())
        first = state["order"][torch.device("cpu")]
        core._sol2_attention(state, cfg, *qkv(1280), keep, ())
        assert state["order"][torch.device("cpu")][1] is first[1]
        out, *_ = core._sol2_attention(state, cfg, *qkv(1344), keep, ())
        assert out.shape[1] == 1344 and state["order"][torch.device("cpu")][1] is not first[1]


def test_half_precision_goes_in_and_comes_back():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernels, "attention", sol2_on_the_cpu.attention)
        out, *_ = core._sol2_attention({"order": None}, {"references": "off", "tau": 1.3}, *(t.half() for t in qkv(640)), ((0, 64),), ())
    assert out.dtype == torch.float16
