"""Taste attention: tilt what chosen blocks' picture rows look FOR, toward what you liked.

Ported from v5. Same learning as Taste steering (liked-minus-disliked on the Taste key), but on the attention queries instead
of the block output. Only the query can move anything: a constant added to every key is cancelled by softmax, and one added to
every value is just Taste steering again. Learned and applied where the rows are NOT yet position-rotated: an average of rotated
rows mostly cancels, and a push added after rotation points somewhere different at every position (steering by WHERE, not
WHAT). Picture rows only. Captured at every block, steers only the named ones. Needs a Taste key.
"""

CONTRACT = 2
ID = "q_steer"
TITLE = "Taste attention"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
FAMILY = "Taste"
STATUS = "experimental"
REQUIRES = ["block_rows"]
HOOKS = ["attention"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Taste attention",
                "hint": "Learns from your ratings and shifts what the picture pays attention to. Does nothing until the Taste key has 2+ liked and 2+ disliked runs."},
    "strength": {"type": "float", "default": 2.0, "min": 0.0, "max": 10.0, "step": 0.05, "label": "Strength", "ui": "slider",
                 "hint": "0 = only learn.", "when": {"enabled": True}},
    "blocks": {"type": "text", "model_blocks": True, "default": "43-44", "label": "Blocks",
               "hint": "Where it steers, e.g. 43-44 or 0,1,47-49. Every block keeps learning either way.", "when": {"enabled": True}},
}
