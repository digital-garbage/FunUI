"""Step merging: at chosen steps, run the step a second time on the same picture with different noise and blend the two answers.

Ported from v5. Step N is answered twice. Picture A is the run's own answer. Picture B is the answer to the same step after A's
picture is re-noised to this step's noise level with a second seed (and so is the sound, when the model has it). The two are then
mixed: merged = base + strength * (other - base). `Merge order` picks the base. "B into A" keeps A's picture and lets B's
variation in; "A into B" starts from B and lets A in. Two independent answers averaged lose contrast, so the mix is rescaled to
the base's own spread. "Second run" keeps a whole second video going beside yours: its first input is the second seed's noise and
every later input is its own last answer re-noised; at the named steps its answer is blended into yours the same way (one extra
pass at every step up to the last one named). "Starting noise" mixes a second seed's noise into the first (free). Costs one extra
model pass per merged step; the second pass is a probe, so no learning feature records it. "Simultaneous actions": with `[A|B]` in
the prompt (Prompt markup) and Alternating prompts > "Read A and B separately" on, the named steps are answered once for each option
(the same picture and noise, a prompt that holds only that option) and merged the same way, instead of the second-seed pass.
"""

CONTRACT = 2
ID = "noise_merge"
TITLE = "Step merging"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {
        "type": "bool", "default": False,
        "label": "Step merging",
        "hint": "At the steps below, answers the step twice with different noise and blends the two. Costs one extra pass per merged step.",
    },
    "what": {
        "type": "enum", "default": "answers", "options": [
            {"value": "answers", "label": "Step answers"},
            {"value": "parallel", "label": "Second run"},
            {"value": "noise", "label": "Starting noise"},
        ],
        "label": "Merge", "ui": "segmented",
        "hint": "Blends in a second seed. Step answers: at chosen steps. Second run: a whole second video (slower). Starting noise: free.",
        "when": {"enabled": True},
    },
    "steps": {
        "type": "text", "default": "1",
        "label": "Steps",
        "hint": "Step numbers from 1, e.g. 1 or 2-3 or 1,4. Steps past the end of the schedule are ignored.",
        "when": {"enabled": True, "what": ["answers", "parallel"]},
    },
    "order": {
        "type": "enum", "default": "b_into_a", "options": [
            {"value": "b_into_a", "label": "B into A"},
            {"value": "a_into_b", "label": "A into B"},
        ],
        "label": "Merge order", "ui": "segmented",
        "hint": "A is your seed's picture, B the same step on a second seed. The first one named is blended in; the other is the base.",
        "when": {"enabled": True, "what": ["answers", "parallel"]},
    },
    "strength": {
        "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
        "label": "Merge strength", "ui": "slider",
        "hint": "0 keeps the base (set by Merge order) untouched, 1 replaces it with the other picture. For starting noise, 0.5 is an even mix.",
        "when": {"enabled": True},
    },
    "fresh": {
        "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
        "label": "Second pass new noise", "ui": "slider",
        "hint": "How much of the step's noise the second pass swaps for the second seed's. 1: all of it. 0: no change.",
        "when": {"enabled": True, "what": "answers"},
    },
    "sound": {
        "type": "bool", "default": True,
        "label": "Merge sound too",
        "hint": "Blends the sound the same way as the picture. Off keeps only the base's own sound.",
        "when": {"enabled": True, "what": ["answers", "parallel"]},
    },
    "seed": {
        "type": "int", "default": -1, "min": -1, "max": 2147483647,
        "label": "Second seed",
        "hint": "The noise for picture B (or the second noise). -1 picks a new one every run; a number gives the same B each time.",
        "when": {"enabled": True},
    },
}
