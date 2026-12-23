"""Parity tests: the pure torch H3 text encoder against ComfyUI 0.46.4.

ComfyUI is only imported here. The tests use tiny random models (real structure: GQA, q/k norm,
interleaved mrope, DeepStack, head_dim 128) in float32 on CPU. The same random state dict is loaded
strictly into ComfyUI's model and ours.
"""

import dataclasses
import math
import os
import random
import sys

import pytest
import torch

COMFY_ROOT = os.environ.get("FUNUI_COMFYUI", "comfyui")          # a ComfyUI checkout to compare with
if not os.path.isdir(os.path.join(COMFY_ROOT, "comfy")):
    pytest.skip("ComfyUI is not available", allow_module_level=True)

sys.path.insert(0, COMFY_ROOT)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.text_encoders.minimax as c_mm  # noqa: E402
import comfy.text_encoders.qwen3vl as c_q3  # noqa: E402
import comfy.text_encoders.qwen_vl as c_vl  # noqa: E402
from comfy.text_encoders.llama import Qwen3VL_32BConfig, Qwen3VL_4BConfig  # noqa: E402

from engine.models.h3 import text_encoder as te  # noqa: E402
from engine.models.h3.tokenizer import H3Tokenizer, MINIMAX_EXTRA_TOKENS  # noqa: E402

TOL = 1e-5
RESULTS = []


@pytest.fixture(scope="module", autouse=True)
def report(request):
    yield
    tr = request.config.pluginmanager.getplugin("terminalreporter")
    lines = ["", "H3 text encoder parity, max abs diff against ComfyUI:"]
    lines += [f"  {name:42s} {d:.3e}  (ref max abs {scale:.2f})" for name, d, scale in RESULTS]
    for line in lines:
        if tr is not None:
            tr.write_line(line)
        else:
            print(line)


@dataclasses.dataclass
class TinyCfg32(Qwen3VL_32BConfig):
    hidden_size: int = 64
    intermediate_size: int = 96
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2


@dataclasses.dataclass
class TinyCfg4(Qwen3VL_4BConfig):
    hidden_size: int = 64
    intermediate_size: int = 96
    num_hidden_layers: int = 6
    num_attention_heads: int = 4
    num_key_value_heads: int = 2


PH3_TAPS = (2, 3, 4, 5, 6)
PH3_DIM = 48
VIS = dict(hidden_size=128, intermediate_size=160, depth=4, deepstack_visual_indexes=[0, 1, 2])


def my_config(ph3):
    vision = te.VisionConfig(hidden_size=128, intermediate_size=160, depth=4, deepstack_visual_indexes=(0, 1, 2), out_hidden_size=64)
    if ph3:
        return te.H3Config(hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                           final_norm=True, vision=vision, hidden_taps=PH3_TAPS, connector_dim=PH3_DIM)
    return te.H3Config(hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                       final_norm=False, vision=vision)


@pytest.fixture(scope="module", autouse=True)
def tiny_comfy():
    saved = (dict(c_q3.QWEN3VL_CONFIGS), dict(c_q3.QWEN3VL_VISION), c_mm.PH3_IMAGE_HIDDEN_STATES, c_mm.PH3_IMAGE_TEXT_DIM)
    c_q3.QWEN3VL_CONFIGS["qwen3vl_32b"] = TinyCfg32
    c_q3.QWEN3VL_CONFIGS["qwen3vl_4b"] = TinyCfg4
    c_q3.QWEN3VL_VISION["qwen3vl_32b"] = dict(VIS)
    c_q3.QWEN3VL_VISION["qwen3vl_4b"] = dict(VIS)
    c_mm.PH3_IMAGE_HIDDEN_STATES = list(PH3_TAPS)
    c_mm.PH3_IMAGE_TEXT_DIM = PH3_DIM
    yield
    c_q3.QWEN3VL_CONFIGS.clear()
    c_q3.QWEN3VL_CONFIGS.update(saved[0])
    c_q3.QWEN3VL_VISION.clear()
    c_q3.QWEN3VL_VISION.update(saved[1])
    c_mm.PH3_IMAGE_HIDDEN_STATES, c_mm.PH3_IMAGE_TEXT_DIM = saved[2], saved[3]


def random_state_dict(model, seed):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for k, p in model.state_dict().items():
        n = torch.randn(p.shape, generator=g)
        if k.endswith("embed_tokens.weight"):
            v = n
        elif k.endswith("pos_embed.weight"):
            v = n * 0.5
        elif k.endswith("input_std") or k.endswith("output_std"):
            v = 0.5 + torch.rand(p.shape, generator=g)
        elif k.endswith("_mean") or k.endswith("sink_embedding"):
            v = n * 0.2
        elif k.endswith("bias"):
            v = n * 0.1
        elif "norm" in k.split(".")[-2] or k.split(".")[-2].endswith("layernorm"):
            v = 1 + 0.2 * n
        else:
            v = n / math.sqrt(p.numel() // p.shape[0])
        sd[k] = v
    return sd


class Env:
    pass


def build_env(ph3, dtype=torch.float32, seed=0):
    env = Env()
    env.ph3 = ph3
    env.key = "qwen3vl_4b" if ph3 else "qwen3vl_32b"
    cls = c_mm.te(te_model=c_mm.PH3ImageTEModel) if ph3 else c_mm.te()
    env.comfy_te = cls(device="cpu", dtype=dtype)
    env.comfy_tok = c_mm.PH3ImageTokenizer() if ph3 else c_mm.MiniMaxH3Tokenizer()
    env.my_tok = H3Tokenizer(extra_tokens=not ph3)

    master = random_state_dict(te.H3TextEncoder(my_config(ph3), device="cpu", dtype=torch.float32), seed)
    env.sd = {k: (v if k.startswith("text_connector") else v.to(dtype)) for k, v in master.items()}
    res = env.comfy_te.load_sd(dict(env.sd))
    assert not res.missing_keys and not res.unexpected_keys, res
    env.my = te.H3TextEncoder(my_config(ph3), device="cpu", dtype=dtype)
    te.load_h3_state_dict(env.my, env.sd)
    env.my.eval()
    return env


@pytest.fixture(scope="module")
def env32():
    return build_env(False)


@pytest.fixture(scope="module")
def env4():
    return build_env(True, seed=1)


def img(h, w, seed):
    return torch.rand((1, h, w, 3), generator=torch.Generator().manual_seed(seed))


def vid(t, h, w, seed):
    return torch.rand((t, h, w, 3), generator=torch.Generator().manual_seed(seed))


def check_entries(ref, mine):
    assert len(ref) == len(mine)
    for r, m in zip(ref, mine):
        assert r[1] == 1.0
        if isinstance(r[0], dict):
            assert isinstance(m, te.VisionBlockEntry)
            assert r[0]["type"] == "image"
            assert torch.equal(r[0]["data"], m.data)
            assert r[0].get("minimax_video_block", False) == m.video
        else:
            assert not isinstance(m, te.VisionBlockEntry) and r[0] == m


def run_case(env, name, text, images=(), ref_items=None, picture_label="<Picture %d>: ", expect_vision=0):
    kw = {} if picture_label == "<Picture %d>: " else {"picture_label": picture_label}
    ref_tokens = env.comfy_tok.tokenize_with_weights(text, images=list(images), minimax_ref_items=ref_items, **kw)
    entries = te.present_prompt(env.my_tok.encode_text, text, images, ref_items, picture_label)
    check_entries(ref_tokens[env.key][0], entries)
    assert sum(isinstance(e, te.VisionBlockEntry) for e in entries) == expect_vision

    cond, pooled, extra = env.comfy_te.encode_token_weights(ref_tokens)
    mine = env.my.encode_entries(entries)

    assert pooled is None
    assert mine.embeds.dtype == torch.float32 == cond.dtype
    assert mine.embeds.shape == cond.shape and cond.shape[0] == 1
    assert torch.equal(mine.token_tags, extra["minimax_token_tags"])
    assert mine.token_tags.dtype == torch.long and mine.token_tags.shape == (cond.shape[1],)
    assert torch.isfinite(mine.embeds).all()
    diff = (mine.embeds - cond).abs().max().item()
    RESULTS.append((f"{'ph3' if env.ph3 else 'h3'}: {name}", diff, cond.abs().max().item()))
    assert diff <= TOL, f"{name}: max abs diff {diff}"
    return mine, cond


LONG = ("The quick brown fox jumps over the lazy dog, 0123456789. Café 你好 \U0001f600 \n" * 40)


# Tokenizer.
def test_extra_token_ids_and_labels():
    tok = H3Tokenizer()
    for t, i in MINIMAX_EXTRA_TOKENS.items():
        assert tok.encode_text(t) == [i]
    assert tok.encode_text("<|vision_start|><|vision_end|><|endoftext|>") == [151652, 151653, 151643]
    plain = H3Tokenizer(extra_tokens=False)
    assert plain.encode_text("<d>") != [151669]
    assert tok.encode_text("") == []


def test_tokenizer_matches_comfy_fuzz():
    ref = c_mm.MiniMaxH3Tokenizer().qwen3vl_32b
    ref4 = c_mm.PH3ImageTokenizer().qwen3vl_4b
    mine, mine4 = H3Tokenizer(), H3Tokenizer(extra_tokens=False)
    specials = ["<|im_start|>", "<|endoftext|>", "<think>", "<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|caption_end|>",
                "<|vision_start|>", "<|image_pad|>", "embedding:x", " embedding:foo", "\\(a\\)", "(a:1.5)", "\n", "\r\n", "\t", "  ",
                "é", "é", "\U0001f600", "你好", "​", "\x00", "123456", "don't", "I'M",
                "<Picture 1>: ", "Picture 2: ", "<Video 1>: ", "<Audio 3>: ", "<2.5 seconds>", "<0.0 seconds>"]
    alphabet = "abc XYZ.,;:!?-_()[]{}<>/\\'\"\n\t 0123456789éüñ你好こんにちは\U0001f600\U0001f389́"
    rng = random.Random(0)
    count = 0
    for _ in range(2500):
        parts = []
        for _ in range(rng.randint(1, 12)):
            if rng.random() < 0.3:
                parts.append(rng.choice(specials))
            else:
                parts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 10))))
        s = "".join(parts)
        a = [t[0] for t in ref.tokenize_with_weights(s, disable_weights=True)[0]]
        b = [t[0] for t in ref4.tokenize_with_weights(s, disable_weights=True)[0]]
        assert a == mine.encode_text(s), repr(s)
        assert b == mine4.encode_text(s), repr(s)
        count += 1
    for s in [LONG * 5, "x" * 20000, "\n" * 500, "".join(chr(c) for c in range(32, 3000)), "a\\)b\\(c", " embedding:z", "embedding:z"]:
        assert [t[0] for t in ref.tokenize_with_weights(s, disable_weights=True)[0]] == mine.encode_text(s)
    RESULTS.append((f"tokenizer fuzz ({count} strings, exact id equality)", 0.0, 0.0))


def test_presentation_matches_comfy_tokenizer():
    ctok, mtok = c_mm.MiniMaxH3Tokenizer(), H3Tokenizer()
    refs = [{"type": "audio"}, {"type": "image", "data": img(40, 40, 1)}, {"type": "video", "data": vid(3, 64, 64, 2)},
            {"type": "audio"}, {"type": "video", "data": vid(4, 64, 32, 3), "timestamps": [0.0, 0.5, 1.25, 2.0]},
            {"type": "image", "data": img(64, 64, 4)}]
    cases = [("", dict()), ("hello", dict()), ("a  b\né\U0001f600", dict(images=[img(32, 32, 5)])),
             ("x", dict(images=[img(32, 32, 5), img(40, 64, 6)], picture_label="Picture %d: ")),
             ("mixed", dict(minimax_ref_items=refs)), ("", dict(minimax_ref_items=[{"type": "audio"}])),
             ("t", dict(minimax_ref_items=[{"type": "video", "data": vid(1, 32, 32, 7)}]))]
    for text, kw in cases:
        ref = ctok.tokenize_with_weights(text, **kw)["qwen3vl_32b"][0]
        mine_kw = {"images": kw.get("images", ()), "ref_items": kw.get("minimax_ref_items")}
        if "picture_label" in kw:
            mine_kw["picture_label"] = kw["picture_label"]
        check_entries(ref, te.present_prompt(mtok.encode_text, text, **mine_kw))


# Preprocessing.
def test_smart_resize_matches_comfy():
    rng = random.Random(1)
    sizes = [(1, 1), (10, 10), (16, 16), (31, 33), (32, 32), (48, 80), (100, 7), (3300, 3900), (5000, 5000), (20000, 30), (1080, 1920), (4000, 6000)]
    sizes += [(rng.randint(1, 6000), rng.randint(1, 6000)) for _ in range(500)]
    for h, w in sizes:
        assert te.smart_resize(h, w, 32, 3136, 12845056) == c_vl.smart_resize(h, w, 32, 3136, 12845056), (h, w)


def test_image_and_video_preprocessing_match_comfy():
    for h, w, seed in [(64, 96, 1), (10, 10, 2), (70, 40, 3), (33, 500, 4), (500, 33, 5)]:
        image = img(h, w, seed)
        ref, grid = c_vl.process_qwen2vl_images(image, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
        mine, g = te.process_image(image)
        assert torch.equal(ref, mine) and tuple(grid[0].tolist()) == g
        ref, grid = c_mm.process_video_block(vid(2, h, w, seed))
        mine, g = te.process_video_block(vid(2, h, w, seed))
        assert torch.equal(ref, mine) and tuple(grid[0].tolist()) == g
    # Above max_pixels the image is scaled down.
    big = torch.rand((1, 3300, 3900, 3))
    ref, grid = c_vl.process_qwen2vl_images(big, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    mine, g = te.process_image(big)
    assert torch.equal(ref, mine) and tuple(grid[0].tolist()) == g
    assert g[1] * g[2] * 256 <= 12845056


def test_mrope_position_ids_and_tags_match_comfy():
    rng = random.Random(3)
    for _ in range(50):
        spans, ref_info, pos = [], [], 0
        for _ in range(rng.randint(1, 4)):
            pos += rng.randint(1, 10)
            gh, gw = rng.randint(1, 5) * 2, rng.randint(1, 5) * 2
            size = gh * gw // 4
            spans.append((pos, size, (1, gh, gw)))
            ref_info.append({"type": "image", "index": pos, "size": size, "extra": {"grid": torch.tensor([[1, gh, gw]])}})
            pos += size
        seq = pos + rng.randint(0, 9)
        assert torch.equal(c_vl.qwen2vl_mrope_position_ids(ref_info, seq, "cpu"), te.mrope_position_ids(spans, seq))
        assert torch.equal(c_mm.token_tags_from_embeds_info(seq, ref_info), te.token_tags(seq, spans))
    assert te.mrope_position_ids([], 7) is None


# State dict layout.
@pytest.mark.parametrize("ph3", [False, True])
def test_state_dict_keys_and_shapes_match_comfy(ph3):
    cls = c_mm.te(te_model=c_mm.PH3ImageTEModel) if ph3 else c_mm.te()
    ref = cls(device="cpu", dtype=torch.float32)
    ref_sd = getattr(ref, "qwen3vl_4b" if ph3 else "qwen3vl_32b").transformer.state_dict()
    mine = te.H3TextEncoder(my_config(ph3), device="cpu", dtype=torch.float32).state_dict()
    assert set(ref_sd) == set(mine)
    for k in ref_sd:
        assert ref_sd[k].shape == mine[k].shape and ref_sd[k].dtype == mine[k].dtype, k


@pytest.mark.parametrize("ph3", [False, True])
def test_config_detection_and_build(ph3):
    model = te.H3TextEncoder(my_config(ph3), device="cpu", dtype=torch.float32)
    sd = random_state_dict(model, 5)
    cfg = te.config_from_state_dict(sd, deepstack_visual_indexes=(0, 1, 2), hidden_taps=PH3_TAPS)
    assert cfg == my_config(ph3)
    built = te.build_text_encoder(sd, deepstack_visual_indexes=(0, 1, 2), hidden_taps=PH3_TAPS)
    entries = te.present_prompt(H3Tokenizer(extra_tokens=not ph3).encode_text, "hello world", images=[img(64, 64, 1)])
    a = built.encode_entries(entries).embeds
    model.load_state_dict(sd)
    assert torch.equal(a, model.eval().encode_entries(entries).embeds)
    # A strict load fails on a missing key.
    bad = dict(sd)
    bad.pop("model.layers.1.mlp.up_proj.weight")
    with pytest.raises(RuntimeError):
        te.build_text_encoder(bad, deepstack_visual_indexes=(0, 1, 2), hidden_taps=PH3_TAPS)


def test_hf_layout_and_extra_keys_are_handled():
    model = te.H3TextEncoder(my_config(True), device="cpu", dtype=torch.float32)
    sd = random_state_dict(model, 6)
    hf = {}
    for k, v in sd.items():
        k = "model.language_model." + k[len("model."):] if k.startswith("model.") else k
        k = "model.visual." + k[len("visual."):] if k.startswith("visual.") else k
        hf[k] = v
    hf["lm_head.weight"] = torch.zeros(3, 3)
    built = te.build_text_encoder(hf, convert_hf=True, deepstack_visual_indexes=(0, 1, 2), hidden_taps=PH3_TAPS)
    assert set(built.state_dict()) == set(sd)


# Vision tower alone.
def test_vision_tower_matches_comfy(env32):
    ref_visual = env32.comfy_te.qwen3vl_32b.transformer.visual
    for grids in ([(1, 4, 6)], [(1, 2, 2)], [(1, 4, 6), (1, 6, 2)], [(2, 4, 4)]):
        n = sum(t * h * w for t, h, w in grids)
        patches = torch.randn(n, 3 * 2 * 16 * 16, generator=torch.Generator().manual_seed(n))
        ref_m, ref_d = ref_visual(patches, torch.tensor(grids))
        m, d = env32.my.visual(patches, grids)
        diffs = [(m - ref_m).abs().max().item()] + [(a - b).abs().max().item() for a, b in zip(d, ref_d)]
        assert len(d) == len(ref_d) == 3 and max(diffs) <= TOL
        RESULTS.append((f"vision tower grids={grids}", max(diffs), ref_m.abs().max().item()))


# Full parity, ComfyUI H3 (32B structure).
def test_h3_text_only(env32):
    run_case(env32, "text only", "A red fox runs through a snowy forest at dawn.")


def test_h3_empty_prompt(env32):
    mine, cond = run_case(env32, "empty prompt", "")
    assert cond.shape[1] == 1 and mine.token_tags.tolist() == [1]
    assert te.present_prompt(env32.my_tok.encode_text, "") == [te.PAD_TOKEN]


def test_h3_long_prompt(env32):
    mine, cond = run_case(env32, "long prompt", LONG)
    assert cond.shape[1] > 1000


def test_h3_special_text(env32):
    run_case(env32, "special tokens and escapes", "a <d> b <|cutoff|> \\(x\\) <think> embedding:foo éé \U0001f600\n\n")


def test_h3_one_picture(env32):
    mine, _ = run_case(env32, "one picture", "make it night", images=[img(64, 96, 1)], expect_vision=1)
    # 6 label tokens, then <|vision_start|>, 6 vision tokens and <|vision_end|> carry tag 0.
    assert mine.token_tags.tolist() == [1] * 6 + [0] * 8 + [1] * (mine.embeds.shape[1] - 14)


def test_h3_one_picture_label_mode(env32):
    run_case(env32, "one picture, 'Picture 1: ' label", "edit", images=[img(70, 40, 2)], picture_label="Picture %d: ", expect_vision=1)


def test_h3_two_pictures(env32):
    mine, _ = run_case(env32, "two pictures", "blend them. " + LONG[:300], images=[img(64, 96, 3), img(70, 40, 4)], expect_vision=2)
    assert (mine.token_tags == 0).sum().item() == (6 + 2) + (6 + 2)


def test_h3_tiny_and_odd_pictures(env32):
    run_case(env32, "tiny pictures", "x", images=[img(10, 10, 5), img(33, 500, 6), img(500, 33, 7)], expect_vision=3)


def test_h3_video_odd_frames(env32):
    items = [{"type": "video", "data": vid(5, 48, 80, 8)}]
    mine, _ = run_case(env32, "video, 5 frames", "the clip", ref_items=items, expect_vision=3)
    assert (mine.token_tags == 0).sum().item() == 3 * (4 + 2)


def test_h3_video_timestamps_and_even_frames(env32):
    items = [{"type": "video", "data": vid(4, 64, 64, 9), "timestamps": [0.0, 0.5, 1.26, 2.0]}]
    run_case(env32, "video, 4 frames, timestamps", "t", ref_items=items, expect_vision=2)


def test_h3_video_single_frame(env32):
    run_case(env32, "video, 1 frame", "t", ref_items=[{"type": "video", "data": vid(1, 40, 40, 10)}], expect_vision=1)


def test_h3_mixed_refs(env32):
    items = [{"type": "audio"}, {"type": "image", "data": img(64, 96, 11)}, {"type": "video", "data": vid(3, 64, 64, 12)},
             {"type": "audio"}, {"type": "image", "data": img(40, 70, 13)}]
    run_case(env32, "mixed refs", "make a scene with all of them", ref_items=items, expect_vision=4)


def test_h3_audio_only_refs(env32):
    run_case(env32, "audio only refs", "", ref_items=[{"type": "audio"}, {"type": "audio"}])


def test_h3_picture_only_no_text(env32):
    run_case(env32, "picture, empty text", "", images=[img(64, 64, 14)], expect_vision=1)


# Full parity, P-H3-Image (4B structure, connector).
def test_ph3_text_only(env4):
    mine, cond = run_case(env4, "text only", "A watercolor of a lighthouse.")
    assert cond.shape[-1] == PH3_DIM


def test_ph3_empty_and_long(env4):
    run_case(env4, "empty prompt", "")
    run_case(env4, "long prompt", LONG)


def test_ph3_pictures(env4):
    run_case(env4, "one picture", "edit", images=[img(64, 96, 1)], picture_label="Picture %d: ", expect_vision=1)
    run_case(env4, "two pictures", "blend", images=[img(64, 96, 2), img(70, 40, 3)], expect_vision=2)


def test_ph3_sink_replaces_first_token(env4):
    mine, _ = run_case(env4, "sink check", "hello there")
    sink = env4.my.text_connector.sink_embedding
    assert torch.equal(mine.embeds[0, 0], sink.detach())


def test_ph3_tokenizer_has_no_extra_tokens(env4):
    run_case(env4, "H3 extra tokens as plain text", "<d> hi </d> <|cutoff|>")


# dtype rules.
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_storage_same_as_comfy(dtype):
    for ph3 in (False, True):
        env = build_env(ph3, dtype=dtype, seed=2)
        run_case(env, f"{str(dtype)[6:]} weights, text", "A castle on a hill.")
        run_case(env, f"{str(dtype)[6:]} weights, picture", "night", images=[img(64, 96, 21)], expect_vision=1)
        assert all(p.dtype == (torch.float32 if "text_connector" in n else dtype) for n, p in env.my.named_parameters())


# Attention hook.
def test_attend_hook(env32):
    calls = []

    def attend(q, k, v, mask):
        calls.append((tuple(q.shape), tuple(k.shape), mask is None))
        return te.sdpa_attend(q, k, v, mask)

    entries = te.present_prompt(env32.my_tok.encode_text, "hook", images=[img(64, 96, 31)])
    base = env32.my.encode_entries(entries)
    hooked = env32.my.encode_entries(entries, attend=attend)
    assert torch.equal(base.embeds, hooked.embeds)
    # 4 vision blocks and 4 decoder layers.
    assert len(calls) == 4 + 4
    lm = [c for c in calls if c[0][1] == 4]
    assert len(lm) == 4 and all(c[1][1] == 2 and not c[2] for c in lm)
    # A different kernel is really used.
    zero = env32.my.encode_entries(entries, attend=lambda q, k, v, m: torch.zeros_like(q))
    assert not torch.allclose(zero.embeds, base.embeds)
    # A single token has no mask.
    calls.clear()
    env32.my.encode_entries([te.PAD_TOKEN], attend=attend)
    assert len(calls) == 4 and all(c[2] for c in calls)


def basic_attend(q, k, v, mask=None):
    """The kernel ComfyUI picks on CPU (attention_basic): float32 einsum and softmax."""
    b, h, s, d = q.shape
    if k.shape[1] != h:
        k = k.repeat_interleave(h // k.shape[1], dim=1)
        v = v.repeat_interleave(h // v.shape[1], dim=1)
    q, k, v = (t.reshape(b * h, -1, d) for t in (q, k, v))
    sim = torch.einsum("b i d, b j d -> b i j", q, k) * d ** -0.5
    if mask is not None:
        sim = sim + mask.reshape(1, s, s)
    return torch.einsum("b i j, b j d -> b i d", sim.softmax(dim=-1), v).reshape(b, h, -1, d)


def test_same_kernel_as_comfy_cpu_is_nearly_bitwise(env32, env4):
    # The 1e-5 level differences above come from sdpa against ComfyUI's CPU einsum kernel.
    for env, name in ((env32, "h3"), (env4, "ph3")):
        items = [img(64, 96, 41), img(70, 40, 42)]
        tokens = env.comfy_tok.tokenize_with_weights("both pictures. " + LONG[:400], images=items)
        cond = env.comfy_te.encode_token_weights(tokens)[0]
        entries = te.present_prompt(env.my_tok.encode_text, "both pictures. " + LONG[:400], images=items)
        mine = env.my.encode_entries(entries, attend=basic_attend).embeds
        diff = (mine - cond).abs().max().item()
        RESULTS.append((f"{name}: two pictures, same CPU kernel", diff, cond.abs().max().item()))
        assert diff <= 1e-6  # measured 0.0 here


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_lower_compute_precision_stays_close(env32, dtype):
    """bf16 and fp16 compute: faster and lighter, output still float32 and close to ComfyUI's float32 result."""
    text = "A red fox runs through a snowy forest at dawn."
    ref_tokens = env32.comfy_tok.tokenize_with_weights(text)
    cond, _, _ = env32.comfy_te.encode_token_weights(ref_tokens)
    entries = te.present_prompt(env32.my_tok.encode_text, text)
    env32.my.compute_dtype = dtype
    try:
        mine = env32.my.encode_entries(entries)
    finally:
        env32.my.compute_dtype = torch.float32
    assert mine.embeds.dtype == torch.float32 and torch.isfinite(mine.embeds).all()
    rel = ((mine.embeds - cond).abs().mean() / cond.abs().mean()).item()
    assert 0 < rel < 0.05, rel
