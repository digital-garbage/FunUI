"""Decisiveness: a temperature for what the model draws (Temporal Score Rescaling).

Ported from v5. Xu et al., arXiv 2510.01184. Each step's prediction is split into "the picture" and "the noise it
thinks is left"; scaling the noise part by r = (eta * s^2 + 1) / (eta * s^2 / k + 1), eta = ((1 - sigma) / sigma)^2,
samples from a sharper (k > 1: more committed, less varied) or broader (k < 1) version of what the model learned.
k = 1 is exactly off. Near pure noise r -> 1, so it cannot disturb the first steps.
Learned: every run tries a k a little off the key's current value, and each rating pulls the value toward the k that
was liked or away from the one that was disliked. Manual: the k you type. Picture only; no extra model call.
The model's answer is edited directly, and the last step is never edited.
"""

CONTRACT = 2
ID = "decisiveness"
TITLE = "Decisiveness"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Decisiveness",
                "hint": "Makes the model commit harder (or looser) to what it draws."},
    "mode": {"type": "enum", "default": "learned", "options": [
        {"value": "learned", "label": "Learn from ratings"}, {"value": "manual", "label": "My value"}],
        "label": "How hard", "ui": "segmented",
        "hint": "Learn from ratings (needs a Taste key): each rating nudges how much it commits toward what you liked. My value: you set it below.",
        "when": {"enabled": True}},
    "level": {"type": "float", "default": 0.0, "min": -10.0, "max": 10.0, "step": 0.5, "label": "Commitment", "ui": "slider",
              "hint": "Above 0 commits harder, below 0 loosens. 0 is off. -10 and +10 push about equally hard.",
              "when": {"enabled": True, "mode": "manual"}},
}
