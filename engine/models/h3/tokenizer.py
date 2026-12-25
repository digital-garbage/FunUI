"""Tokenizer for the MiniMax H3 text encoder (Qwen3-VL vocabulary).

Ported from ComfyUI (GPL-3.0), ComfyUI 0.46.4: comfy/text_encoders/minimax.py
(MiniMaxQwenSDTokenizer, add_text), comfy/text_encoders/qwen3vl.py
(Qwen3VLSDTokenizer) and comfy/sd1_clip.py (SDTokenizer.tokenize_with_weights).

It uses the `tokenizers` package only. The tokenizer files live in ./tokenizer
(see the README.txt there). ComfyUI ships vocab.json and merges.txt, so the
`tokenizers.Tokenizer` is built here the same way transformers builds
Qwen2Tokenizer.
"""

import json
import os
import re

from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE

# Ids are fixed by the released H3 tokenizer, they follow </think> (151668).
MINIMAX_EXTRA_TOKENS = {"<d>": 151669, "</d>": 151670, "<|cutoff|>": 151671,
                        "<|lyrics_start|>": 151672, "<|lyrics_end|>": 151673,
                        "<|caption_start|>": 151674, "<|caption_end|>": 151675}

PRETOKENIZE_REGEX = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "tokenizer")


def build_tokenizer(directory=DEFAULT_DIR, extra_tokens=MINIMAX_EXTRA_TOKENS):
    with open(os.path.join(directory, "tokenizer_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    model = BPE.from_file(os.path.join(directory, "vocab.json"), os.path.join(directory, "merges.txt"),
                          dropout=None, unk_token=None, continuing_subword_prefix="",
                          end_of_word_suffix="", fuse_unk=False, byte_fallback=False)
    tok = Tokenizer(model)
    tok.decoder = decoders.ByteLevel()
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])

    # Added tokens get consecutive ids after the BPE vocabulary, in id order.
    added = {int(i): t for i, t in config["added_tokens_decoder"].items()}
    tokens = [AddedToken(added[i]["content"], special=added[i]["special"], normalized=added[i]["normalized"],
                         lstrip=added[i]["lstrip"], rstrip=added[i]["rstrip"], single_word=added[i]["single_word"])
              for i in sorted(added)]
    tokens += [AddedToken(t, special=True, normalized=False) for t in extra_tokens]
    tok.add_tokens(tokens)

    for i, t in added.items():
        assert tok.token_to_id(t["content"]) == i, t["content"]
    for t, i in extra_tokens.items():
        assert tok.token_to_id(t) == i, t
    return tok


def _escape_important(text):
    text = text.replace("\\)", "\0\1")
    return text.replace("\\(", "\0\2")


def _unescape_important(text):
    text = text.replace("\0\1", ")")
    return text.replace("\0\2", "(")


class H3Tokenizer:
    """Turns one text segment into ids, like one `add_text` call in ComfyUI.

    No special tokens are added and an empty segment gives no ids. The empty
    prompt pad token is handled in text_encoder.present_prompt.
    """

    def __init__(self, directory=DEFAULT_DIR, extra_tokens=True):
        """extra_tokens=False is the P-H3-Image tokenizer, which does not add the H3 tokens."""
        self.tokenizer = build_tokenizer(directory, MINIMAX_EXTRA_TOKENS if extra_tokens else {})

    def encode_text(self, text):
        # the backend's SDTokenizer runs the text through its prompt-weight escaping even with
        # weights disabled, so "\(" and "\)" lose the backslash.
        text = _unescape_important(_escape_important(text))
        # It also splits the text before every "embedding:" that follows whitespace and
        # tokenizes the pieces one by one, which can change the BPE boundaries there.
        split = re.split(r"(?<=\s)embedding:", text)
        pieces = [split[0]] + ["embedding:" + s for s in split[1:]]
        ids = []
        for piece in pieces:
            if piece != "":
                ids.extend(self.tokenizer.encode(piece, add_special_tokens=False).ids)
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)
