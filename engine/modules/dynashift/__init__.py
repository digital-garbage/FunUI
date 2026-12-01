"""DynaShift: a noise-schedule shift that changes from step to step and follows the schedule it is given.

Ported from v5. A flow model's noise levels (sigmas) are often bent with one fixed "shift":
sigma' = s*sigma / (1 + (s-1)*sigma). Above 1 spends more of the run at high noise (layout and motion),
below 1 more at low noise (detail). This module bends the schedule the run was given, with a shift that moves
from "Shift at the start" to "Shift at the end" across the whole run (Two stages cut the bent schedule, so
they follow it). Few-step runs get the full effect and long runs fade it out. The first and last noise level
stay as they are. Video and sound share the noise levels, so both follow. No extra model pass.
"""

CONTRACT = 2
ID = "dynashift"
TITLE = "DynaShift"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = []
HOOKS = ["schedule"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Shift the noise schedule step by step",
                "hint": "Bends the noise levels of the chosen scheduler, built for turbo and few-step runs. No extra model calls."},
    "start": {"type": "float", "default": 1.5, "min": 0.01, "max": 100.0, "step": 0.5, "label": "Shift at the start", "ui": "slider",
              "hint": "Above 1 spends the early steps on layout and motion, below 1 on detail. 1 = no change.", "when": {"enabled": True}},
    "end": {"type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.5, "label": "Shift at the end", "ui": "slider",
            "hint": "The same for the last steps; the shift moves from the start value to this one across the run.", "when": {"enabled": True}},
    "adapt": {"type": "bool", "default": True, "label": "Fade out on long runs",
              "hint": "Full effect up to 8 steps, weaker as the run gets longer.", "when": {"enabled": True}},
}
