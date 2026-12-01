"""Momentum Guidance: smooth the fine-motion steps with a running average of past directions.

Ported from v5. Each step's direction (where the model says the picture should move) is averaged into a
running memory. Once the noise has fallen below a level, the current direction is blended toward that memory,
which calms jitter in the refinement steps. It is the late-step partner of ALG, which acts on the early ones
(arXiv:2602.20360). It can damp motion; that is the price of averaging. The model's answer is edited directly,
so the sampler steps along the blended direction. The last step is never edited. Only the picture is touched,
never the sound.
"""

CONTRACT = 2
ID = "momentum"
TITLE = "Momentum guidance"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Smooth the fine motion",
                "hint": "Calms jitter in the last steps. May also soften motion."},
    "strength": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "label": "How much", "ui": "slider",
                 "hint": "0 = nothing, 1 = follow the running average completely.", "when": {"enabled": True}},
    "decay": {"type": "float", "default": 0.5, "min": 0.0, "max": 0.95, "step": 0.05, "label": "How long it remembers", "ui": "slider",
              "hint": "High values hold on to the noisy first steps and make garbage on short schedules.", "when": {"enabled": True}},
    "below_sigma": {"type": "float", "default": 0.975, "min": 0.0, "max": 1.0, "step": 0.025, "label": "Starts at noise level", "ui": "slider",
                    "hint": "Acts once the noise has dropped below this.", "when": {"enabled": True}},
}
