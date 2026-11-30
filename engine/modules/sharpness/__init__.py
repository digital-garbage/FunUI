"""Sharpness: win back fine detail late in the run, with any sampler.

Ported from v5. Each step's prediction of the finished picture is pushed away from the previous step's,
which keeps the detail the smoothing steps wear off. No extra model call: one picture-sized subtraction per
step, only in the chosen last part of the run. Only the picture is touched, never the sound.
"""

CONTRACT = 2
ID = "sharpness"
TITLE = "Sharpness"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Restore fine detail",
                "hint": "Wins back detail late in the run. No extra model calls."},
    "amount": {"type": "float", "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "label": "How much",
               "ui": "slider", "hint": "0 = nothing. 0.2 to 0.4 is typical.", "when": {"enabled": True}},
    "last_part": {"type": "float", "default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05,
                  "label": "Last part of the run", "ui": "slider",
                  "hint": "The share of the steps, counted from the end, that are sharpened.", "when": {"enabled": True}},
}
