"""Velocity bias: at the step where the clip's structure forms, rotate the picture toward the motion your liked clips had.

Ported from v5. Every run records the direction the model was moving the picture at the structure step (the step nearest 90% of
the starting noise). Rating a clip liked banks it. Then, at that step, the current latent is turned toward the average banked
direction, without adding energy (the size is kept), and with a cap so it never wipes the current clip. A thin overlay of
remembered motion: the best use is crossing a remembered action onto a new prompt, and it can re-insert a cut your liked clips
had. "Like the nearest liked prompt" picks one real clip's motion instead of the average of all. Banked directions are the size of
the whole latent, so a clip is only matched with banked clips of the same shape. Picture only. Needs a Taste key.
"""

CONTRACT = 2
ID = "velocity_bias"
TITLE = "Velocity bias"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call", "schedule"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Remember the motion I liked",
                "hint": "Nudges the clip's structure toward the motion of clips you liked. A thin overlay, not a copy."},
    "strength": {"type": "float", "default": 0.15, "min": 0.0, "max": 3.0, "step": 0.05, "label": "How much", "ui": "slider",
                 "hint": "0 = only learn. Higher turns the clip further toward the remembered motion.", "when": {"enabled": True}},
    "nearest": {"type": "bool", "default": False, "label": "Like the nearest liked prompt",
                "hint": "Copy one liked clip's motion (the closest prompt) instead of the average of all.", "when": {"enabled": True}},
}
