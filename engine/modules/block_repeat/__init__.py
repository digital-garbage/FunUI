"""Block repeat: run chosen blocks a second time, inside one sampler step.

x' = x + f(x), then x'' = x' + f(x'). No VAE round trip, no re-noise, no extra step: one more block forward per
repeat, ~2% of a step per block on a 50-block model. A repeat is a trajectory re-roll (a different take on the same prompt), not a
sharpening pass. The band 20-41 behaved best; pushing further (more passes, wider spans) drifts out of distribution. "Video only"
keeps the extra pass for the picture rows and gives text and sound the single pass, because repeating the sound rows is the lead
suspect for the unprompted dialogue band 31-40 invents. Every block repeats in place.
"""

CONTRACT = 2
ID = "block_repeat"
TITLE = "Block repeat"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
FAMILY = "Block"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["block"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Block repeat",
                "hint": "Runs the blocks you pick below more than once inside each step. The same prompt and seed then give a different take. Each extra pass makes a step a little slower."},
    "blocks": {"type": "text", "model_blocks": True, "default": "31-40", "label": "Blocks",
               "hint": "e.g. 31-40, or 20,35. Somewhere in 20-41 works best.", "when": {"enabled": True}},
    "times": {"type": "int", "default": 1, "min": 1, "max": 4, "label": "Extra passes",
              "hint": "1 = each block runs twice. More drifts further.", "when": {"enabled": True}},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider", "label": "Repeat strength",
                 "hint": "How much of what the extra passes add is kept. 1 = all of it, 0.5 = half, 0 = the same result as no repeat. Lower it if a block distorts the picture. The step takes as long either way.",
                 "when": {"enabled": True}},
    "steps": {"type": "int", "default": 0, "min": -50, "max": 50, "label": "Which steps",
              "hint": "0 = every step. 3 = only the last 3. -3 = only the first 3.", "when": {"enabled": True}},
    "video_only": {"type": "bool", "default": False, "label": "Video only",
                   "hint": "Keeps the sound out of it. Try this if people start talking unprompted.", "when": {"enabled": True}},
}
