"""Taste slider: over the last half of the steps, lean the picture toward what your liked prompts have in common.

Ported from v5. FreeSliders (arXiv 2511.00103), in score space: the step is predicted twice more, with the prompt's words
nudged a little TOWARD and a little AWAY from your taste, and the picture moves by the difference: base + eta * (plus - minus).
The taste direction is where your liked clips' prompts sit relative to the average of everything you rated. "Similar prompts
only" takes the direction from liked clips whose prompts resemble this one, when any do. Costs two extra model passes per step
while it acts (the last half). Words only; picture only: sound is the base prediction's. Needs 3 liked clips on the Taste key.
"""

CONTRACT = 2
ID = "score_slider"
TITLE = "Taste slider"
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
    "enabled": {"type": "bool", "default": False, "label": "Taste slider",
                "hint": "Leans the finish toward what your liked prompts share. Needs 3 liked clips. Costs 2 extra passes per late step."},
    "strength": {"type": "float", "default": 1.0, "min": -3.0, "max": 3.0, "step": 0.25, "label": "Slider", "ui": "slider",
                 "hint": "Positive leans toward your taste, negative away. 0 = only learn.", "when": {"enabled": True}},
    "similar": {"type": "bool", "default": False, "label": "Similar prompts only",
                "hint": "Learn only from liked clips whose prompt resembles this one, when there are any.", "when": {"enabled": True}},
}
