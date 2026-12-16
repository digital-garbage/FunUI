"""Taste steering: push chosen blocks' picture rows toward what you liked.

Ported from v5. REINS-style ("Pulling The REINS", arXiv:2606.17257), training-free: every run records the average picture row
at every block on its last step. Once a block has 2+ liked and 2+ disliked runs on the Taste key, liked-minus-disliked is added
back into that block's picture rows, scaled by their own size. Captured at EVERY block, steers only the named ones: changing
which blocks steer never starts the learning over. Captured before the push, so what is learned is the model's own behaviour,
not this run's strength. Picture rows only. Sound follows through joint attention. With a Block map of the model, the strength is
spread between the blocks by what each can take. Needs a Taste key.
"""

CONTRACT = 2
ID = "reins"
TITLE = "Taste steering (REINS)"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
FAMILY = "Taste"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["block"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Taste steering (REINS)",
                "hint": "Adds stylistic changes according to your ratings. Needs 2+ liked and 2+ disliked runs on the Taste key."},
    "strength": {"type": "float", "default": 0.01, "min": 0.0, "max": 2.0, "step": 0.01, "label": "Strength", "ui": "slider",
                 "hint": "0 only learns. Start with a low value around 0.02; too high breaks the picture.", "when": {"enabled": True}},
    "blocks": {"type": "text", "model_blocks": True, "default": "43-44", "label": "Blocks",
               "hint": "Where it steers, e.g. 43-44. Recommended: any, except 0-2 and 46-49. Every block keeps learning either way.",
               "when": {"enabled": True}},
}
