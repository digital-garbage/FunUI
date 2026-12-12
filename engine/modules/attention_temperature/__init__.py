"""Randomizer: loosen or tighten how firmly chosen blocks weigh the prompt.

Ported from v5. Scales the query before attention at the named blocks, which is softmax temperature without
ever building the score matrix: Q/T . K == (Q . K)/T. Above 1 the model is less sure which tokens matter and
wanders; below 1 it commits harder to what the prompt already made confident. It can only re-weigh what is in
context, so unlike added noise it stays inside the prompt. Validated on H3 by eye: keep it moderate, and off
blocks a steering module is already pushing on. Known good: 0.75x (sharper) at blocks 2-10, or blocks 29-46.
With a Block map of the model, the change is spread between the blocks by what each can take.
"""

CONTRACT = 2
ID = "attention_temperature"
TITLE = "Randomizer"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
FAMILY = "Attention"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = ["attention"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Randomizer",
                "hint": "Makes the model more adventurous or more literal with your prompt."},
    "amount": {"type": "float", "default": -0.25, "min": -0.9, "max": 3.0, "step": 0.05, "label": "Amount", "ui": "slider",
               "hint": "Below zero sticks closer to the prompt, above zero wanders. Keep it small.", "when": {"enabled": True}},
    "blocks": {"type": "text", "model_blocks": True, "default": "2-10", "label": "Blocks",
               "hint": "e.g. 2-10 or 29-46. Keep away from blocks a steering feature uses.", "when": {"enabled": True}},
}
