"""Sharpen the video prediction during sampling, with no extra model calls.

Classic extrapolates the previous sharpened prediction as in v5. Advanced tracks
the spatial detail in consecutive predictions and favours consistent changes.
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
                "hint": "Acts while the picture forms, over the last steps of the run (Last part of the run sets how many). Wins back fine detail. No extra model calls. Clarity sharpens the finished frames instead."},
    "method": {"type": "enum", "default": "classic", "label": "Method",
               "options": [{"value": "classic", "label": "Classic"}, {"value": "advanced", "label": "Advanced"}],
               "hint": "Classic boosts the whole change between predictions. Advanced targets spatial detail and backs off when the change reverses.",
               "when": {"enabled": True}},
    "amount": {"type": "float", "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "label": "How much",
               "ui": "slider", "hint": "0 = nothing. 0.2 to 0.4 is typical.", "when": {"enabled": True}},
    "last_part": {"type": "float", "default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05,
                  "label": "Last part of the run", "ui": "slider",
                  "hint": "Advanced rounds up to whole steps and needs a previous prediction at the same resolution.", "when": {"enabled": True}},
}
