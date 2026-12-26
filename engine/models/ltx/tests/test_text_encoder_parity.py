"""The LTX 2.3 text reader in text_encoder.py against ComfyUI's Gemma 3 and projection, tiny sizes, float32 CPU."""

import io

import pytest
import torch

from .ref import comfy

import comfy.text_encoders.gemma4 as gemma4  # noqa: E402  (after ref has set ComfyUI up)
import comfy.text_encoders.llama as llama  # noqa: E402
import comfy.text_encoders.lt as lt  # noqa: E402

from engine.models.ltx import text_encoder as te  # noqa: E402

TINY = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=7, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8)
WINDOW = 5


@pytest.fixture(scope="module")
def pair():
    with pytest.MonkeyPatch.context() as patch:        # ComfyUI fixes these on the class
        patch.setattr(llama.Gemma3_12B_Config, "head_dim", TINY["head_dim"])
        patch.setattr(llama.Gemma3_12B_Config, "sliding_attention", [WINDOW] * 5 + [False])
        config = llama.Gemma3_12B_Config(**{k: v for k, v in TINY.items() if k != "head_dim"})
        ref = llama.Llama2_(config, device="cpu", dtype=torch.float32, ops=comfy.ops.disable_weight_init)
        g = torch.Generator().manual_seed(0)
        for p in ref.parameters():
            p.data = 0.15 * torch.randn(p.shape, generator=g)
        ref.requires_grad_(False).eval()
        mine = te.Gemma(te.GemmaConfig(window=WINDOW, **TINY))
        mine.model.load_state_dict(ref.state_dict(), strict=True)
        mine.requires_grad_(False).eval()
        yield ref, mine


def ref_states(ref, ids, pad=0):
    """The way ComfyUI reads an LTX prompt: padding in front, masked away, then cut off again."""
    tokens = torch.tensor([[0] * pad + ids])
    mask = torch.tensor([[0] * pad + [1] * len(ids)])
    _, states = ref(tokens, attention_mask=mask, intermediate_output="all", final_layer_norm_intermediate=False, dtype=torch.float32)
    return states[:, :, pad:]


@pytest.mark.parametrize("length,pad", [(3, 0), (WINDOW + 7, 0), (4, 11)])
def test_hidden_states(pair, length, pad):
    ref, mine = pair
    ids = [2] + [7 + i % 50 for i in range(length - 1)]
    want = ref_states(ref, ids, pad)
    got = torch.stack(list(mine.hidden_states(torch.tensor(ids))), dim=1)
    assert got.shape == want.shape == (1, TINY["num_hidden_layers"] + 1, length, 32)
    assert (got - want).abs().max() <= 5e-5


def test_projection(pair):
    ref, mine = pair
    width = 32 * (TINY["num_hidden_layers"] + 1)
    theirs = lt.DualLinearProjection(width, 24, 12, dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init)
    g = torch.Generator().manual_seed(1)
    for p in theirs.parameters():
        p.data = 0.05 * torch.randn(p.shape, generator=g)
    ours = te.TextProjection(width, 24, 12, hidden_size=32)
    ours.load_state_dict(theirs.state_dict(), strict=True)
    ids = [2, 9, 11, 13]
    want = theirs(ref_states(ref, ids))
    got = te.encode(mine, ours, ids)
    assert got.shape == (1, 4, 36) and (got - want).abs().max() <= 5e-5


def test_config_from_shapes(pair):
    _, mine = pair
    found = te.config_from_state_dict({k: tuple(v.shape) for k, v in mine.state_dict().items()})
    assert found == te.GemmaConfig(**TINY)
    with pytest.raises(ValueError, match="neither Gemma 3 nor Gemma 4"):
        te.config_from_state_dict({"model.embed_tokens.weight": (1, 1)})


def test_tokenizer_puts_one_start_token_and_keeps_markers_whole():
    sentencepiece = pytest.importorskip("sentencepiece")
    made = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(["a red fox runs over the snow", "the quiet sea at night", "rain on a tin roof"] * 20),
        model_writer=made, vocab_size=40, hard_vocab_limit=False, minloglevel=2, bos_id=2, eos_id=1, unk_id=3, pad_id=0)
    tokenizer = te.Tokenizer(made.getvalue())
    plain = tokenizer("a red fox")
    assert plain[0] == te.BOS and plain.count(te.BOS) == 1 and len(plain) > 1
    assert tokenizer("a red<end_of_turn> fox").count(te.END_OF_TURN) == 1
    assert tokenizer("") == [te.BOS]


TINY4 = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=13, num_attention_heads=4,
             num_key_value_heads=2)


@pytest.fixture(scope="module")
def pair4():
    with pytest.MonkeyPatch.context() as patch:
        for name, value in (("head_dim", 8), ("global_head_dim", 16), ("sliding_attention", [WINDOW] * 5 + [False])):
            patch.setattr(gemma4.Gemma4_12B_Config, name, value)
        ref = gemma4.Gemma4Transformer(gemma4.Gemma4_12B_Config(**TINY4), device="cpu", dtype=torch.float32,
                                       ops=comfy.ops.disable_weight_init)
        g = torch.Generator().manual_seed(4)
        for p in list(ref.parameters()):
            p.data = 0.15 * torch.randn(p.shape, generator=g)
        for layer in ref.layers:
            layer.layer_scalar.copy_(0.5 + torch.rand(1, generator=g))
        ref.requires_grad_(False).eval()
        sizes = te.config_from_state_dict({"model." + k: v for k, v in ref.state_dict().items()})
        assert (sizes.version, sizes.head_dim, sizes.global_head_dim, sizes.num_key_value_heads,
                sizes.global_key_value_heads) == (4, 8, 16, 2, 1)
        sizes.window = WINDOW
        mine = te.Gemma(sizes)
        mine.model.load_state_dict(ref.state_dict(), strict=True)
        mine.requires_grad_(False).eval()
        yield ref, mine


@pytest.mark.parametrize("length,pad", [(3, 0), (2 * WINDOW + 7, 0), (4, 11)])
def test_gemma4_hidden_states(pair4, length, pad):
    ref, mine = pair4
    ids = [2] + [7 + i % 50 for i in range(length - 1)]
    want = ref_states(ref, ids, pad)
    got = torch.stack(list(mine.hidden_states(torch.tensor(ids))), dim=1)
    assert got.shape == want.shape == (1, TINY4["num_hidden_layers"] + 1, length, 32)
    assert (got - want).abs().max() <= 5e-5


def test_gemma4_tokenizer_starts_with_the_start_token():
    tokenizers = pytest.importorskip("tokenizers")
    inner = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 3, "a": 4, "fox": 5}, unk_token="[UNK]"))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    inner.add_special_tokens(["<turn|>"])
    mine = te.JsonTokenizer(inner.to_str().encode("utf-8"))
    ids = mine("a fox <turn|>")
    assert ids[:3] == [2, 4, 5] and ids[-1] == inner.token_to_id("<turn|>") and len(ids) == 4
