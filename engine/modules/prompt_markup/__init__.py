"""Prompt markup: (word:1.5) and [a|b] in the prompt.

Ported from v5. The markup comes OUT before the encoder reads the text (Qwen reads "(word:1.5)" as punctuation in your sentence) and is
applied AFTER, once the words can be found in the encoded text. The weight is an attention BIAS on that phrase's key positions
(softmax(logits + log w) multiplies the key's share of the attention by w), and a biased call runs dense attention. `[a|b]` (two things
that happen at once) changes nothing by itself: it leaves one prompt per option for Step merging and Alternating prompts to use.
If the words cannot be placed, the markup is stripped and said to be unused, never silently ignored.
"""

CONTRACT = 2
ID = "prompt_markup"
TITLE = "Prompt markup"
SIDE = "server"
STATION = "prepare"
MOUNT = "generation.prompt"
CATEGORY = "conditioning"
FAMILY = "Prompt"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = ["attention"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": True, "label": "Prompt markup",
                "hint": "Reads (word:1.5) weights and [a|b] options in the prompt. Off: the prompt goes in as typed."},
}
