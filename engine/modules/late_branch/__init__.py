"""Late-branch guidance: push each step's picture away from a deliberately weakened copy.

Ported from v5. STG-style skip guidance made cheap enough for CFG 1: the weak copy shares every block before the
branch with the normal one, so it only re-runs the tail. Branching late costs a few blocks a step, not a second
forward. guided = normal + w * (normal - weak), picture only; sound can still react. The last step runs no weak
copy. w is learned from ratings (drawn on this computer when the run is sent) or typed. Costs one tail re-run per step.
"""

CONTRACT = 2
ID = "late_branch"
TITLE = "Late-branch guidance"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call", "block"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Late-branch guidance",
                "hint": "Pushes the picture away from a weakened copy of itself. Each step re-runs the blocks after the Branch block once more: about 15% more per step at the default block."},
    "mode": {"type": "enum", "default": "learned", "options": [
        {"value": "learned", "label": "Learn from ratings"}, {"value": "manual", "label": "My value"}],
        "label": "How strong", "ui": "segmented",
        "hint": "Learn from ratings (needs a Taste key): each rating nudges how much the push is toward what you liked. My value: you set it below.",
        "when": {"enabled": True}},
    "strength": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.5, "step": 0.05, "label": "Strength", "ui": "slider",
                 "hint": "0 does nothing; above 1 is strong.", "when": {"enabled": True, "mode": "manual"}},
    "block": {"type": "int", "default": 43, "min": 1, "max": 49, "label": "Branch block",
              "hint": "The weak copy is made from this block on, so a later block costs less and changes less. Must be a block of the model (1 up to one before the last).", "when": {"enabled": True}},
}
