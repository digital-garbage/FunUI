"""Taste prompt nudge: over the last half of the steps, shift the prompt's words toward what your liked prompts have in common.

Ported from v5. The same learned direction as the Taste slider (liked prompts relative to everything rated), applied the cheap
way: the words the model reads are nudged once per step, with no extra model passes. It grows from nothing at the halfway point
as the steps go on. Words only: reference-picture rows are left alone. Needs 3 liked clips on the Taste key, and shares the
slider's learning, so turning on either teaches both.
"""

CONTRACT = 2
ID = "prompt_nudge"
TITLE = "Taste prompt nudge"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
FAMILY = "Taste"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = []
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Taste prompt nudge",
                "hint": "Over the last half of the steps, shifts the prompt toward what your liked prompts share. Needs 3 liked clips. Free: no extra passes."},
    "strength": {"type": "float", "default": 0.02, "min": 0.0, "max": 0.1, "step": 0.005, "label": "How much", "ui": "slider",
                 "hint": "Small is plenty: it adds up over the steps. 0 = only learn.", "when": {"enabled": True}},
    "similar": {"type": "bool", "default": False, "label": "Similar prompts only",
                "hint": "Learn only from liked clips whose prompt resembles this one, when there are any.", "when": {"enabled": True}},
}
