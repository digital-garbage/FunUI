"""Lead the video toward what was liked. On H3 prompt and previous-frame attention are adjusted together in blocks 10 through 45 throughout
sampling; on LTX its text, picture and sound layers each have an amount of their own (ltx.py)."""

CONTRACT = 2
ID = "attention_steering"
TITLE = "Attention steering"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["steerable"]             # attention whose layers it knows: H3's and LTX's
HOOKS = ["attention", "step_after"]
SWITCH = "enabled"

# A small starting bias. The client learns both signed amounts from rated trials.
START = (0.03, 0.03)
BASE_RANGE = .06
MAX_RANGE = .24  # four times the initial range, at most one logit per key
RANGE_STEP = .02

# LTX: what is steered, and into how many parts its blocks are cut. A clip's record is [levers, groups].
LEVERS = ("prompt", "previous", "sound")
GROUPS = 4


def logit_limit(prompt, temporal):
    return min(1., .25 * max(1., abs(prompt)/BASE_RANGE, abs(temporal)/BASE_RANGE))

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Attention steering",
                "hint": "Changes how closely the video follows your prompt and the frame before (with LTX also the sound), and learns the amounts from your ratings. "
                        "Uses up to 2,000 ratings of the Taste key and gives more weight to similar scenes. "
                        "Variability feedback adjusts how widely it explores. Experimental."},
    "force": {"type": "bool", "default": False, "label": "Forced strength",
              "hint": "A test of how far steering can go. Uses the two strengths below instead of what your ratings taught, "
                      "and learns nothing from the clip.", "when": {"enabled": True}},
    "force_prompt": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the prompt",
                     "hint": "Above 0 follows the prompt more, below 0 less. Learned steering stays between -0.24 and 0.24.",
                     "when": {"enabled": True, "force": True}},
    "force_previous": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the previous frame",
                       "hint": "Above 0 keeps closer to the frame before, below 0 moves away from it. Learned steering stays between -0.24 and 0.24.",
                       "when": {"enabled": True, "force": True}},
    "force_sound": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the sound",
                    "hint": "Above 0 the picture follows the sound more, such as lips and footsteps, below 0 less. Learned steering stays between -0.24 and 0.24.",
                    "when": {"enabled": True, "force": True}, "trait": "sound_layers"},
}

# Both directions can vary independently. Include single-control trials too.
TRIALS = (START, (-.03, .03), (.03, -.03), (-.03, -.03),
          (.06, 0.), (0., .06), (-.06, 0.), (0., -.06),
          (.06, .06), (-.06, .06), (.06, -.06), (-.06, -.06))

# Neutral, then a single phase strengthened or softened.
PHASES = ((1., 1., 1.),) + tuple(
    tuple(g if i == j else 1. for i in range(3))
    for g in (.75, 1.25) for j in range(3))


def blend(base, target):
    return tuple(.75*a + .25*b for a, b in zip(base, target))
