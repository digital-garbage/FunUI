"""LoRA matching and the per-run weight additions, on small stand-in models (no checkpoint needed).
The check against v5 on the real SD 1.5 checkpoint is not part of the suite (it needs that checkpoint)."""

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.lora import keys
from engine.modules.lora import server as lora_server

nn = torch.nn


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = nn.Linear(8, 24, bias=False)
        self.out_proj = nn.Linear(8, 8, bias=False)


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 32, bias=False)
        self.fc2 = nn.Linear(16, 8, bias=False)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.mlp = Attn(), Mlp()


class TinyDit(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])


def pair(out, width, rank=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out, rank, generator=g), torch.randn(rank, width, generator=g)


def test_every_dialect_of_the_two_matrices_is_read():
    up, down = pair(8, 8)
    for u, d in keys.PAIRS:
        got, other = keys.split({f"m{u}": up, f"m{d}": down, "m.alpha": torch.tensor(1.0)})
        assert list(got) == ["m"] and got["m"].alpha == 1.0 and other == 0


def test_locon_mid_and_other_kinds_are_counted_not_half_applied():
    up, down = pair(8, 8)
    got, other = keys.split({"a.lora_up.weight": up, "a.lora_down.weight": down, "a.lora_mid.weight": up,
                             "b.hada_w1_a": up, "c.lora_up.weight": up, "c.lora_down.weight": down})
    assert list(got) == ["c"] and other == 2


def test_comfy_names_and_a_training_wrapper_find_their_layers():
    dit = TinyDit()
    up, down = pair(24, 8)
    plain = keys.match({"diffusion_model.blocks.1.attn.qkv_proj.lora_B.weight": up,
                        "diffusion_model.blocks.1.attn.qkv_proj.lora_A.weight": down}, {"denoiser": dit}, "h3")
    assert [(c, n) for c, n, _p in plain.found] == [("denoiser", "blocks.1.attn.qkv_proj")]
    wrapped = keys.match({"base_model.model.dit.blocks.0.attn.qkv_proj.lora_B.weight": up,
                          "base_model.model.dit.blocks.0.attn.qkv_proj.lora_A.weight": down}, {"denoiser": dit}, "h3")
    assert len(wrapped.found) == 1 and wrapped.how != "as-is"


def test_a_wrong_shape_is_dropped_and_a_missing_layer_counted():
    dit = TinyDit()
    up, down = pair(9, 8)
    m = keys.match({"blocks.0.attn.out_proj.lora_B.weight": up, "blocks.0.attn.out_proj.lora_A.weight": down,
                    "blocks.7.attn.out_proj.lora_B.weight": up, "blocks.7.attn.out_proj.lora_A.weight": down},
                   {"denoiser": dit}, "h3")
    assert not m.found and m.dropped == 1 and m.unplaced == 1


@pytest.mark.parametrize("family", ["h3", "h3_image"])
def test_diffusers_h3_q_k_v_land_on_their_rows_and_fc1_halves_swap(family):
    dit = TinyDit()
    lora = {}
    for i, part in enumerate(("to_q", "to_k", "to_v")):
        up, down = pair(8, 8, seed=i)
        lora[f"transformer.transformer_blocks.0.attn.{part}.lora_B.weight"] = up
        lora[f"transformer.transformer_blocks.0.attn.{part}.lora_A.weight"] = down
    up, down = pair(32, 8, seed=9)
    lora["transformer.transformer_blocks.0.ff.net.0.proj.lora_B.weight"] = up
    lora["transformer.transformer_blocks.0.ff.net.0.proj.lora_A.weight"] = down
    m = keys.match(lora, {"denoiser": dit}, family)
    rows = sorted(p.rows for c, n, p in m.found if n == "blocks.0.attn.qkv_proj")
    assert rows == [(0, 8), (8, 8), (16, 8)]
    fc1 = next(p for c, n, p in m.found if n == "blocks.0.mlp.fc1")
    assert torch.equal(fc1.up, torch.cat((up[16:], up[:16])))


def test_only_k_trained_still_finds_its_offset():
    up, down = pair(8, 8)
    m = keys.match({"transformer_blocks.1.attn.to_k.lora_B.weight": up, "transformer_blocks.1.attn.to_k.lora_A.weight": down},
                   {"denoiser": TinyDit()}, "h3")
    assert [p.rows for _c, _n, p in m.found] == [(8, 8)]


def test_sd15_diffusers_names_reach_ldm_layers():
    m = keys.sd_unet_diffusers()
    assert m["down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] == "input_blocks.1.1.transformer_blocks.0.attn1.to_q"
    assert m["up_blocks.1.resnets.0.conv1"] == "output_blocks.3.0.in_layers.2"
    assert m["up_blocks.0.upsamplers.0.conv"] == "output_blocks.2.1.conv"
    assert m["up_blocks.1.upsamplers.0.conv"] == "output_blocks.5.2.conv"
    assert m["mid_block.resnets.1.time_emb_proj"] == "middle_block.2.emb_layers.1"


@pytest.mark.parametrize("spelling", ["unet.{}.lora_A.weight", "unet.{}.lora.down.weight", "base_model.model.{}.lora_A.weight", "{}.lora_A.weight", "lora_unet_{_}.lora_down.weight"])
def test_every_sd15_layer_is_found_in_every_spelling_a_trainer_writes(spelling):
    names = keys.sd_unet_diffusers()

    class Net(nn.Module):
        def named_modules(self, *a, **k):
            return iter([(ldm, nn.Linear(4, 4, bias=False)) for ldm in names.values()])
    lora = {}
    for diff in names:
        down = spelling.format(diff, _=diff.replace(".", "_"))
        lora[down] = torch.zeros(2, 4)
        lora[down.replace("lora_A", "lora_B").replace("down.weight", "up.weight").replace("lora_down", "lora_up")] = torch.zeros(4, 2)
    got = keys.match(lora, {"denoiser": Net()}, "sd15")
    assert (len(got.found), got.unplaced) == (len(names), 0)


@pytest.mark.parametrize("conv", [False, True])
def test_an_addition_equals_a_merged_weight_and_leaves_no_trace(conv):
    torch.manual_seed(0)
    layer = nn.Conv2d(4, 6, 3, padding=1) if conv else nn.Linear(4, 6)
    x = torch.randn(2, 4, 5, 5) if conv else torch.randn(3, 4)
    before = layer(x)
    weight = layer.weight.detach().clone()
    up, down = pair(6, 36 if conv else 4)
    p = keys.Pair(up, down, alpha=1.0)
    hooks = RunHooks()
    hooks.additions.add(layer, lora_server._addition(layer, p, 0.7 * 0.5))
    got = layer(x)
    merged = weight + 0.35 * (up @ down).reshape(weight.shape)
    want = torch.nn.functional.conv2d(x, merged, layer.bias, padding=1) if conv else torch.nn.functional.linear(x, merged, layer.bias)
    assert torch.allclose(got, want, atol=1e-5)
    hooks.close()
    assert torch.equal(layer(x), before) and torch.equal(layer.weight, weight)


class FakeModel:
    family = "h3"

    def __init__(self):
        self.dit = TinyDit()

    def components(self):
        return {"denoiser": self.dit, "text_encoder": None}


def test_the_module_applies_picked_files_in_order_and_says_so(tmp_path):
    from safetensors.torch import save_file
    up, down = pair(8, 8)
    save_file({"blocks.0.attn.out_proj.lora_B.weight": up.contiguous(), "blocks.0.attn.out_proj.lora_A.weight": down.contiguous()},
              str(tmp_path / "style.safetensors"))
    save_file({"nothing.lora_B.weight": up.contiguous(), "nothing.lora_A.weight": down.contiguous()}, str(tmp_path / "other.safetensors"))
    files = {"a" * 64: tmp_path / "style.safetensors", "b" * 64: tmp_path / "other.safetensors"}
    ctx = type("C", (), {"model_file": staticmethod(lambda sha: files[sha])})()
    model, hooks = FakeModel(), RunHooks()
    run = ModuleRun("lora", {"file_1": "a" * 64, "strength_1": 0.5, "file_2": "b" * 64,
                             "file_3": "", "file_8": "a" * 64}, hooks, ctx, model=model)
    lora_server.load(run)
    assert len(hooks.additions) == 2                       # the first and the last of the eight
    assert run.notes[0].startswith("style.safetensors applied (1 model weights at 0.5")
    assert "matched NOTHING" in run.notes[1]
    hooks.close()


def test_a_lora_for_one_stage_acts_only_while_that_stage_runs():
    torch.manual_seed(1)
    layer = nn.Linear(4, 6)
    x = torch.randn(3, 4)
    before = layer(x)
    up, down = pair(6, 4)
    hooks = RunHooks()
    hooks.additions.add(layer, lora_server._addition(layer, keys.Pair(up, down, alpha=1.0), 1.0, stage=2))
    hooks.additions.current = None                       # a plain run: a Second-stage LoRA has no stage to act in
    assert torch.equal(layer(x), before)
    hooks.additions.current = 1
    assert torch.equal(layer(x), before)
    hooks.additions.current = 2
    assert not torch.allclose(layer(x), before)
    hooks.close()


def test_fastvideo_h3_names_from_the_mix_forcing_lora_reach_the_native_layers():
    """Mix Forcing's file: transformer_blocks.N.attn.to_q / to_out and ff.fc_in / fc_out, plain lora_A / lora_B (no .weight)."""
    dit = TinyDit()
    lora = {}
    for i, part in enumerate(("to_q", "to_k", "to_v")):
        up, down = pair(8, 8, seed=i)
        lora[f"transformer_blocks.0.attn.{part}.lora_B"], lora[f"transformer_blocks.0.attn.{part}.lora_A"] = up, down
    up, down = pair(32, 8, seed=9)
    lora["transformer_blocks.0.ff.fc_in.lora_B"], lora["transformer_blocks.0.ff.fc_in.lora_A"] = up, down
    m = keys.match(lora, {"denoiser": dit}, "h3")
    assert sorted(p.rows for c, n, p in m.found if n == "blocks.0.attn.qkv_proj") == [(0, 8), (8, 8), (16, 8)]
    fc1 = next(p for c, n, p in m.found if n == "blocks.0.mlp.fc1")
    assert torch.equal(fc1.up, torch.cat((up[16:], up[:16])))


def test_a_codec_opsd_file_acts_on_the_reference_rows_only(tmp_path):
    """A file noted gazer = codec: its addition touches the rows the model names (the references) and no others, is never merged, and takes its alpha from the notes."""
    from safetensors.torch import save_file
    up, down = pair(8, 8, rank=4)
    save_file({"blocks.0.attn.out_proj.lora_B.weight": up.contiguous(), "blocks.0.attn.out_proj.lora_A.weight": down.contiguous()},
              str(tmp_path / "codec.safetensors"), metadata={"gazer": "codec", "lora_alpha": "2"})
    ctx = type("C", (), {"model_file": staticmethod(lambda sha: tmp_path / "codec.safetensors")})()
    model, hooks = FakeModel(), RunHooks()
    run = ModuleRun("lora", {"file_1": "a" * 64, "merge": True}, hooks, ctx, model=model)
    lora_server.load(run)
    assert "acts on the reference tokens only" in run.notes[0]
    layer = model.dit.blocks[0].attn.out_proj
    x = torch.randn(1, 6, 8)
    plain = layer(x)
    span = model.dit.ref_rows
    assert layer(x).equal(plain)                                   # no rows named for this call: nothing added
    span.start, span.end = 2, 5
    got = layer(x)
    assert got[:, :2].equal(plain[:, :2]) and got[:, 5:].equal(plain[:, 5:])
    expect = plain[:, 2:5] + 0.5 * torch.nn.functional.linear(torch.nn.functional.linear(x[:, 2:5], down), up)   # alpha 2 over rank 4
    assert torch.allclose(got[:, 2:5], expect, atol=1e-5)
    hooks.close()


@pytest.mark.parametrize("side", [1, 3])
@pytest.mark.parametrize("kind", ["lokr", "loha", "oft"])
def test_the_other_adapter_kinds_work_on_a_convolution_as_on_a_changed_weight(kind, side):
    from backend import adapters
    layer = torch.nn.Conv2d(8, 16, side, stride=2, padding=side // 2)
    g = torch.Generator().manual_seed(3)
    t = lambda *s: torch.randn(*s, generator=g) * 0.1  # noqa: E731
    k = side * side
    if kind == "lokr":
        lora = {"a.lokr_w1": t(4, 2), "a.lokr_w2": t(4, 4, side, side)}
        change = torch.kron(lora["a.lokr_w1"][..., None, None], lora["a.lokr_w2"])
    elif kind == "loha":
        lora = {"a.hada_w1_a": t(16, 2), "a.hada_w1_b": t(2, 8 * k), "a.hada_w2_a": t(16, 2), "a.hada_w2_b": t(2, 8 * k)}
        change = ((lora["a.hada_w1_a"] @ lora["a.hada_w1_b"]) * (lora["a.hada_w2_a"] @ lora["a.hada_w2_b"])).reshape(16, 8, side, side)
    else:
        lora = {"a.oft_blocks": t(4, 4, 4)}
        turn = torch.block_diag(*adapters.oft_matrix(lora["a.oft_blocks"]))
        change = torch.einsum("oc,oihw->cihw", turn, layer.weight) - layer.weight
    spec = keys.specs_of(lora)["a"]
    assert spec.fits(layer)
    x = torch.randn(1, 8, 9, 7, generator=g)
    want = torch.nn.functional.conv2d(x, layer.weight + change, layer.bias, stride=2, padding=side // 2)
    hooks = RunHooks()
    hooks.additions.add(layer, spec.addition(1.0, layer))
    assert torch.allclose(layer(x), want, atol=1e-5)
    hooks.close()


def test_a_peft_dora_is_counted_not_applied_as_a_plain_pair():
    up, down = pair(8, 8)
    pairs, other = keys.split({"a.lora_B.weight": up, "a.lora_A.weight": down, "a.lora_magnitude_vector": torch.ones(8)})
    assert not pairs and other == 1


def test_a_file_for_the_full_model_finds_the_same_blocks_in_a_shorter_one():
    dit = TinyDit()                                            # 2 blocks, made from a model of 4 without its blocks 1 and 2
    dit.dropped_blocks = [1, 2]
    full = {}
    for n in range(4):
        up, down = pair(8, 8, seed=n)
        full.update({f"diffusion_model.blocks.{n}.attn.out_proj.lora_B.weight": up, f"diffusion_model.blocks.{n}.attn.out_proj.lora_A.weight": down})
    m = keys.match(full, {"denoiser": dit}, "h3")
    assert m.removed == 2 and not m.unplaced
    placed = {n: p.up for _c, n, p in m.found}
    assert torch.equal(placed["blocks.0.attn.out_proj"], pair(8, 8, seed=0)[0]) and torch.equal(placed["blocks.1.attn.out_proj"], pair(8, 8, seed=3)[0])
    own = {k: v for k, v in full.items() if ".0." in k or ".1." in k}          # trained on the shorter model itself: its numbers are right
    m = keys.match(own, {"denoiser": dit}, "h3")
    assert m.removed == 0 and torch.equal({n: p.up for _c, n, p in m.found}["blocks.1.attn.out_proj"], pair(8, 8, seed=1)[0])
    refiner = {**full, "token_refiner.blocks.1.attn.out_proj.lora_B.weight": up, "token_refiner.blocks.1.attn.out_proj.lora_A.weight": down}
    assert "token_refiner.blocks.1.attn.out_proj.lora_B.weight" in keys.renumbered(refiner, dit)[0]


def test_a_shorter_model_says_which_blocks_it_was_made_without():
    from engine.models.h3 import dit
    assert dit.dropped_blocks({"h3tiny": '{"dropped_blocks": [6, 7, 15], "blocks": 42}'}) == [6, 7, 15]
    assert dit.dropped_blocks({}) == dit.dropped_blocks(None) == dit.dropped_blocks({"h3tiny": "x"}) == []


def test_a_lora_for_one_stage_works_in_the_whole_run_when_the_run_is_not_split():
    """Two stages may find nothing to split (Growing picture at the full size, Steppe for the frame rate alone): the LoRA is not lost."""
    from backend.sampling import steppers
    from engine.models.h3 import sampling as S, server as h3
    from engine.modules.two_stage.server import Stages

    class Denoiser(nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.lin, self.told = nn.Linear(24, 24, bias=False), []
            nn.init.zeros_(self.lin.weight)

        def preprocess_text_embeds(self, e):
            return e

        def forward(self, video, audio, *a, **kw):
            self.told.append(bool(self.lin(torch.ones(1, 24)).abs().sum()))
            return torch.zeros_like(video), torch.zeros_like(audio)

    def used(settings, stage, steppe=None):
        model = h3.H3.__new__(h3.H3)
        model.denoiser, model.sampling = Denoiser(), S.ModelSamplingAV()
        hooks, notes = RunHooks(), []
        hooks.additions.add(model.denoiser.lin, lora_server._addition(model.denoiser.lin, keys.Pair(torch.ones(24, 1), torch.ones(1, 24), alpha=1.0), 1.0, stage=stage))
        cond = type("C", (), {"embeds": torch.zeros(1, 3, 8), "token_tags": torch.zeros(1, 3)})()
        model._denoise(cond, [torch.Size([1, 24, 2, 8, 8]), torch.Size([1, 32, 2, 8])], 1, torch.linspace(1, 0, 5), steppers.STEPPERS["euler"], hooks.stepper(),
                       torch.device("cpu"), state=hooks.state, run_hooks=hooks, stages=Stages(settings, notes.append, steppe=steppe), note=notes.append)
        assert hooks.additions.current is None
        return model.denoiser.told, " ".join(notes)

    for settings, steppe in (({"finish_by": "c2s", "c2s_size": 1.0}, None), ({"finish_by": "steppe", "steppe_size": False, "steppe_frames": True}, (None, None))):
        for stage in (1, 2):
            told, notes = used(settings, stage, steppe)
            assert told and all(told) and "works in the whole run" in notes
    assert used({"steps": 2, "refine_steps": 2, "resize": "bicubic"}, 2)[0] == [False, False, True, True]


def test_the_text_encoder_half_of_a_lora_for_one_stage_always_counts(tmp_path):
    from safetensors.torch import save_file
    model, hooks = FakeModel(), RunHooks()
    encoder = nn.Module()
    encoder.layers = nn.ModuleList([nn.Linear(8, 8)])
    model.components = lambda: {"denoiser": model.dit, "text_encoder": encoder}
    up, down = pair(8, 8)
    save_file({"text_encoder.layers.0.lora_B.weight": up.contiguous(), "text_encoder.layers.0.lora_A.weight": down.contiguous()}, str(tmp_path / "t.safetensors"))
    ctx = type("C", (), {"model_file": staticmethod(lambda sha: tmp_path / "t.safetensors")})()
    run = ModuleRun("lora", {"file_1": "x", "strength_1": 1.0, "text_strength_1": 1.0, "stage_1": "Second"}, hooks, ctx, model=model)
    lora_server.load(run)
    assert [a.stage for items in hooks.additions.by_layer.values() for a in items] == [None], run.notes
    hooks.close()


@pytest.mark.parametrize("low", [("w1",), ("w2",), ("w1", "w2")])
def test_a_lokr_file_counts_its_alpha_once(low):
    """alpha / rank scales the Kronecker product, whichever halves are stored low-rank."""
    torch.manual_seed(3)
    lora, halves = {"lin.alpha": torch.tensor(1.0)}, {}
    for name in ("w1", "w2"):
        if name in low:
            a, b = torch.randn(4, 2), torch.randn(2, 4)
            lora[f"lin.lokr_{name}_a"], lora[f"lin.lokr_{name}_b"], halves[name] = a, b, a @ b
        else:
            lora[f"lin.lokr_{name}"] = halves[name] = torch.randn(4, 4)
    layer = nn.Linear(16, 16, bias=False)
    nn.init.zeros_(layer.weight)
    x = torch.randn(3, 16)
    got = keys.specs_of(lora)["lin"].addition(1.0, layer).apply(x, layer(x))
    assert torch.allclose(got, x @ (torch.kron(halves["w1"], halves["w2"]) / 2).T, atol=1e-5)


def test_a_slot_at_strength_zero_never_looks_for_its_file():
    def gone(sha):
        raise AssertionError("the file was looked for")
    model, hooks = FakeModel(), RunHooks()
    run = ModuleRun("lora", {"file_1": "a" * 64, "strength_1": 0.0, "text_strength_1": 0.0}, hooks,
                    type("C", (), {"model_file": staticmethod(gone)})(), model=model)
    lora_server.load(run)
    assert len(hooks.additions) == 0 and run.notes == ["LoRA 1: both strengths are 0, not applied"]
    hooks.close()
