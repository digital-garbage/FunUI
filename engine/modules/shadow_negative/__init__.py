"""Shadow negative: give the negative prompt a job on a model that ignores it.

Ported from v5 (itself from the community "H3 Shadow Negative" pack, MIT, Basic scope). H3 samples at CFG 1, so the negative branch is
never evaluated. This runs the negative text through the SAME blocks as a second, "shadow" stream and pushes the real stream's
attention output away from it, NAG-style: normalised and norm-capped, so it cannot run away. Heavier than a one-off embedding edit:
it re-derives the push at every block, every step (roughly one extra attention pass per block while it is active).

A block this replaces is not run through any other module's block hook installed UNDERNEATH it: the forward is this module's own.
"Leave other block features alone" skips those blocks instead, so both keep working, each on its own blocks. Needs a negative prompt.
"""

CONTRACT = 2
ID = "shadow_negative"
TITLE = "Shadow negative"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["negative_prompt", "block_rows"]
HOOKS = ["block"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Use the negative prompt",
                "hint": "This model ignores negative prompts; this makes it steer away from yours."},
    "video_scale": {"type": "float", "default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1, "label": "Picture push", "ui": "slider",
                    "hint": "How hard the picture moves away from the negative. 1 = off.", "when": {"enabled": True}},
    "audio_scale": {"type": "float", "default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1, "label": "Sound push", "ui": "slider",
                    "hint": "Same for the sound. 1 = off.", "when": {"enabled": True}},
    "tau": {"type": "float", "default": 2.5, "min": 1.0, "max": 8.0, "step": 0.05, "label": "Limit", "ui": "slider",
            "hint": "Caps how far any one spot can be pushed. Lower is safer.", "when": {"enabled": True}},
    "alpha": {"type": "float", "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Mix", "ui": "slider",
              "hint": "How much of the pushed result is kept.", "when": {"enabled": True}},
    "start": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "label": "From", "ui": "slider",
              "hint": "Where in the steps it starts, 0 = first step.", "when": {"enabled": True}},
    "end": {"type": "float", "default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01, "label": "Until", "ui": "slider",
            "hint": "Where it stops, 1 = last step.", "when": {"enabled": True}},
    "compose": {"type": "bool", "default": False, "label": "Leave other block features alone",
                "hint": "Skips blocks another feature is already using, so both keep working.", "when": {"enabled": True}},
}
