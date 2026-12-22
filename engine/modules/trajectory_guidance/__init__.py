"""Taste guidance: every step's predicted picture is nudged toward what was rated up, through the whole run.

Ported from v5. Motion and layout are settled in the first half of the steps, which the late-half gate the other
learning features share never reaches. This keeps one judge per quarter of the schedule, each trained on what the
prediction looked like during ITS quarter, each steering only inside its own quarter. v4's probe measured the early
half carrying ~88% of the late half's rating signal across 51 rated runs: the direction was unanimous, nothing alone
was significant. A quarter with too few ratings just does not act; the run says which do. Needs a Taste key.
"""

CONTRACT = 2
ID = "trajectory_guidance"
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
                "hint": "Acts through the whole run: motion and layout in the first steps, look and finish in the last ones. Nudges each clip toward what you rated up, after 10+ rated clips (some liked, some disliked)."},
    "strength": {"type": "float", "default": 0.02, "min": 0.0, "max": 0.2, "step": 0.005, "label": "Strength", "ui": "slider",
                 "hint": "0 = only learn. 0.02 is a gentle start.", "when": {"enabled": True}},
}
