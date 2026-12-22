"""Taste guidance: nudge each late step's predicted picture toward what you rated up.

Ported from v5. Every run keeps a small fingerprint of its final predicted picture beside your rating (on this
computer). Once 10+ rated clips exist, a tiny judge learns to rank them, and over the last half of the steps the
prediction is moved along the judge's gradient. No extra model pass: one backward through a few hundred thousand
weights. `strength` is a fraction of the picture's own size per fully open step (0.02 = 2%). Sound untouched.
Refuses batched predictions. Needs a Taste key.
"""

CONTRACT = 2
ID = "output_guidance"
TITLE = "Taste guidance"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
FAMILY = "Taste"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Taste guidance",
                "hint": "Acts in the second half of the steps, on look and finish. Nudges each clip toward what you rated up, after 10+ rated clips (some liked, some disliked)."},
    "strength": {"type": "float", "default": 0.02, "min": 0.0, "max": 0.2, "step": 0.005, "label": "Strength", "ui": "slider",
                 "hint": "0 = only learn. 0.02 is a gentle start.", "when": {"enabled": True}},
}
