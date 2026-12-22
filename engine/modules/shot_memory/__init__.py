"""Shot memory: the starting noise remembers the shots you liked.

Ported from v5. With the prompt fixed, what a like or dislike reacts to is mostly the SHOT: where things sit, how the
frame is split. The model decides that from the coarse part of the starting noise, so a rating lands on the thing that
caused it instead of on an averaged direction in a space thousands of dimensions wide. Each run's coarse noise (one value
per 4x4-latent cell per channel, averaged over the whole clip) waits beside your rating. The next run then either reuses a
liked shot (its coarse noise blended into the fresh noise, the fine noise always fresh so the details are new) or starts
fresh. Both choices learn from ratings (Thompson draws, made on this computer when the run is sent): whether reusing beats
fresh for this key, which liked shot, and how strongly. A liked child is a shot in its own right, so good shots breed.
The noise stays unit Gaussian. Zero model calls. Sound noise is never touched. Uses model-specific ratings.
"""

CONTRACT = 2
ID = "shot_memory"
TITLE = "Shot memory"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = []
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Shot memory",
                "hint": "For similar prompts, sometimes reuse coarse starting noise from shots with approved composition. Learned for each model file, or under your Taste key."},
    "mode": {"type": "enum", "default": "learned", "options": [
        {"value": "learned", "label": "Learn from ratings"}, {"value": "manual", "label": "My value"}],
        "label": "How much", "ui": "segmented",
        "hint": "Learn from ratings: each rating nudges how much is reused toward what you liked. My value: you set it below.",
        "when": {"enabled": True}},
    "amount": {"type": "float", "default": 0.7, "min": 0.0, "max": 0.95, "step": 0.05, "label": "Reuse amount", "ui": "slider",
               "hint": "How much of the liked layout carries over. 0 = none.", "when": {"enabled": True, "mode": "manual"}},
}
