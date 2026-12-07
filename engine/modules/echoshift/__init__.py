"""EchoShift: steer each late step's predicted picture away from clips you disliked.

Ported from v5. A negative prompt for a model that ignores negative prompts, made of your own disliked clips
instead of words. Every run keeps its final picture latent beside your rating (on this computer); when a run
is sent, the latest disliked and liked clips go with it. Then, over the last half of the steps:
1. each frame of the current prediction is matched (cosine, on a pooled fingerprint) against every disliked
   frame, by content and not time; a disliked clip made from a different prompt counts less;
2. a frame that matches above the threshold has the matched frame's direction taken out of it, harder the
   closer the match. Once the unwanted thing is gone the match drops and it stops by itself.
With 2+ liked and 2+ disliked clips at this size it also nudges every frame along liked minus disliked.
No extra model pass. Sound untouched. Needs a Taste key. Confirmed on H3 by eye at threshold 0.6 in v5.
"""

CONTRACT = 2
ID = "echoshift"
TITLE = "EchoShift"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Avoid what I disliked",
                "hint": "Over the last half of the steps, steers away from clips you rated down (and toward ones you liked, once there are at least two liked and two disliked clips of this size). Needs a Taste key."},
    "strength": {"type": "float", "default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05, "label": "Strength", "ui": "slider",
                 "hint": "0 = only learn.", "when": {"enabled": True}},
    "threshold": {"type": "float", "default": 0.6, "min": 0.3, "max": 0.95, "step": 0.05, "label": "How alike before it acts", "ui": "slider",
                  "hint": "Lower acts on looser resemblance. 0.95 almost never acts.", "when": {"enabled": True}},
}
