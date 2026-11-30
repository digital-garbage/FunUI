Tokenizer files for the MiniMax H3 text encoder (Qwen3-VL).

vocab.json, merges.txt and tokenizer_config.json are copied unchanged from
ComfyUI 0.46.4, comfy/text_encoders/qwen25_tokenizer/. ComfyUI ships no
tokenizer.json, so ../tokenizer.py builds the `tokenizers` object from these
three files (byte level BPE, NFC normalizer, the Qwen2 split regex, and the
added tokens listed in tokenizer_config.json).

Origin and licence: this is the Qwen2/Qwen2.5/Qwen3 byte level BPE vocabulary
published by the Qwen team with the Qwen3-VL models. The Qwen3 and Qwen3-VL
model releases are under the Apache License 2.0, and the transformers
Qwen2Tokenizer these files are meant for is Apache-2.0 too. The ComfyUI tree
(GPL-3.0) carries no separate licence file for these three files, so the
Apache-2.0 attribution is taken from the upstream Qwen releases and was not
verified against a licence file shipped next to them.
