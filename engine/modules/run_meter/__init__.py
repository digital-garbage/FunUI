"""Run meter: numbers that tell two runs apart, for finding which setting made a picture worse.

Ported from v5. It adds no model call. At every step it reads the model's own answer (the picture it predicts) and takes a
few picture-sized sums: how much fine grain the answer has across the picture and over time, and how much it still changes
from the previous step's answer. The sums stay on the card until the run is over, then one line per step is noted and a small
summary is saved. The next run with the same seed, steps and size is compared with the saved one, so flipping one setting and
rendering again shows what it did to the grain and to the settling. Only the picture is read, never the sound; nothing changes.
"""

CONTRACT = 2
ID = "run_meter"
TITLE = "Run meter"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Measure the run",
                "hint": "Logs how grainy the picture is and how much it changes each step, and compares with the run before it when that one used the same seed, steps and size."},
}
