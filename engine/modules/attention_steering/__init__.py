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
LEVERS = ("prompt", "previous", "sound", "structure", "sound_prompt")
# How far ratings may take each, inside what stayed clean on real clips. Less prompt loses the action long before the picture suffers, and
# a picture that hears too little of the sound has nothing to move the lips to. From 2 up the picture trembles, freezes or breaks.
LTX_RANGES = {"prompt": (-.25, 1.), "previous": (-1., 1.), "sound": (-.5, 1.),
              "structure": (0., 0.), "sound_prompt": (0., 0.)}           # no range yet: ratings leave these two alone
STRUCTURE_BLOCK = 28       # the block whose own attention Lightricks weakens to see what structure is worth (STG)
FORCED = ("force_prompt", "force_previous", "force_sound", "force_structure", "force_sound_prompt")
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
                     "hint": "Above 0 follows the prompt more, below 0 less. Ratings stay between -0.24 and 0.24, with LTX between -0.25 and 1. "
                             "LTX pictures suffer from about 2.",
                     "when": {"enabled": True, "force": True}},
    "force_previous": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the previous frame",
                       "hint": "Above 0 keeps closer to the frame before, below 0 moves away from it. Ratings stay between -0.24 and 0.24, with LTX between -1 and 1. "
                               "LTX pictures suffer from about 2 and -2.",
                       "when": {"enabled": True, "force": True}},
    "force_sound": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the sound",
                    "hint": "How much the motion follows the sound, such as lips and footsteps. The sound itself stays the same. Ratings stay between -0.5 and 1.",
                    "when": {"enabled": True, "force": True}, "trait": "sound_layers"},
    "force_structure": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Structure",
                        "hint": "Above 0 should hold shapes and moving things together better, below 0 loosens them. Ratings do not touch it yet.",
                        "when": {"enabled": True, "force": True}, "trait": "sound_layers"},
    "force_sound_prompt": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull of the sound to the prompt",
                           "hint": "Above 0 the sound follows your prompt more, for lines or noises it skips. Too much can spoil the sound. Ratings do not touch it yet.",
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
