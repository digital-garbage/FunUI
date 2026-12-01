"""STAS: steer the massive activations of a video DiT (arXiv 2603.17825).

Ported from v5. A few channels of a video transformer's hidden state carry huge values ("massive activations"),
strongest on the first frame and on the edges of each latent frame. They act as the model's own rescalers. STAS sets
them, at one block and over the first steps only, to alpha x their current peak. The rows are every token of the first
latent frame plus the first and last 8% of every frame's tokens; the channels are those whose peak is over 50x the mean
magnitude (at most 8). Paper settings: one block ~30% deep, first 20 of 50 steps, alpha 1.2-2.5 (tested on Wan and
CogVideoX, not H3). No extra model call. Alpha is learned from ratings (drawn on this computer) or typed. Whether H3 has
massive channels at the chosen block is unknown: the run says which it found, or that it steered nothing. Keep this block
different from Late-branch guidance's branch block.
"""

CONTRACT = 2
ID = "stas"
TITLE = "Massive-activation steering"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["block"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Massive-activation steering",
                "hint": "Boosts the model's own rescaling channels on the first frame and frame edges, early on."},
    "mode": {"type": "enum", "default": "learned", "options": [
        {"value": "learned", "label": "Learn from ratings"}, {"value": "manual", "label": "My value"}],
        "label": "How strong", "ui": "segmented",
        "hint": "Learn from ratings: each rating nudges how much the boost is toward what you liked. My value: you set it below.",
        "when": {"enabled": True}},
    "alpha": {"type": "float", "default": 2.0, "min": 0.5, "max": 3.0, "step": 0.1, "label": "Alpha", "ui": "slider",
              "hint": "Higher boosts more. The paper used 1.2-2.5.", "when": {"enabled": True, "mode": "manual"}},
    "block": {"type": "int", "default": 15, "min": 0, "max": 49, "label": "Block",
              "hint": "About 30% deep, as in the paper (15 of H3's 50).", "when": {"enabled": True}},
}
