"""Lead the video toward what was liked. On H3 prompt and previous-frame attention are adjusted together in blocks 10 through 45 throughout
sampling, with the strength of the words in each third of the blocks (text_dials.py); on LTX its text, picture and sound layers each have an amount of their own (ltx.py)."""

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
LEVERS = ("prompt", "previous", "sound", "structure")
# How far ratings may take each, inside what stayed clean on real clips. Less prompt or structure loses the action long before the picture suffers, and
# a picture that hears too little of the sound has nothing to move the lips to. From 2 up the picture trembles, freezes or breaks.
LTX_RANGES = {"prompt": (-.25, 1.), "previous": (-1., 1.), "sound": (-.5, 1.), "structure": (-.25, 1.)}
STRUCTURE_BLOCK = 28       # the block whose own attention Lightricks weakens to see what structure is worth (STG)
FORCED = ("force_prompt", "force_previous", "force_sound", "force_structure")
GROUPS = 4


def logit_limit(prompt, temporal):
    return min(1., .25 * max(1., abs(prompt)/BASE_RANGE, abs(temporal)/BASE_RANGE))

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Attention steering",
                "hint": "Changes how closely the video follows your prompt and the frame before (with LTX also the sound, with MiniMax H3 also how strongly your words act in the early, middle and late blocks), and learns the amounts from your ratings. "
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
                        "hint": "Above 0 adds detail, below 0 takes motion away. Ratings stay between -0.25 and 1. Pictures get overloaded with detail from about 2.",
                        "when": {"enabled": True, "force": True}, "trait": "sound_layers"},
    "interpret": {"type": "bool", "default": False, "label": "Learned interpretation", "trait": "h3_blocks",
                  "hint": "Varies how H3 understands the same words. Ratings guide both strength and exploration. Can change sound too.",
                  "when": {"enabled": True, "force": False}},
    "manual_strength": {"type": "bool", "default": False, "label": "Set interpretation strength by hand", "trait": "h3_blocks",
                        "when": {"enabled": True, "force": False, "interpret": True}},
    "interpret_strength": {"type": "float", "default": .35, "min": 0., "max": 2., "step": .05, "ui": "slider",
                           "label": "Interpretation strength", "trait": "h3_blocks",
                           "hint": "How far the meaning can shift. Zero keeps the original, high values can lose the action.",
                           "when": {"enabled": True, "force": False, "interpret": True, "manual_strength": True}},
    "manual_exploration": {"type": "bool", "default": False, "label": "Set exploration by hand", "trait": "h3_blocks",
                           "when": {"enabled": True, "force": False, "interpret": True}},
    "interpret_exploration": {"type": "float", "default": .6, "min": 0., "max": 1., "step": .05, "ui": "slider",
                              "label": "Exploration", "trait": "h3_blocks",
                              "hint": "Higher values try more directions with different seeds. Agreement between ratings narrows the search even at the same setting.",
                              "when": {"enabled": True, "force": False, "interpret": True, "manual_exploration": True}},
    "motion_adapter": {"type": "bool", "default": False, "label": "Train motion adapter", "trait": "h3_blocks",
                       "hint": "Try camera moves, local changes, rhythm and coherent foreground movement. Moving objects can be mistaken for characters. Ratings tune the input change and the strength at each of blocks 0–15. Reset separately in Taste files.",
                       "when": {"enabled": True, "force": False}},
    "motion_taste": {"type": "bool", "default": False, "label": "Motion taste", "trait": "h3_blocks",
                     "hint": "With exploration on, tries variations from the first liked clip with measurable motion. Uses predictions when they work across prompts.",
                     "when": {"enabled": True, "force": False, "interpret": True}},
    "favorites": {"type": "bool", "default": False, "label": "Keep several favorites", "trait": "h3_blocks",
                     "hint": "Choose among recurring liked directions. Rejections reduce the chance of revisiting a direction.",
                     "when": {"enabled": True, "force": False, "interpret": True}},
    "wide_interpret": {"type": "bool", "default": False, "label": "Explore more encoder layers", "trait": "h3_blocks",
                     "hint": "Try three additional changes in the reading and learn their directions from ratings.",
                     "when": {"enabled": True, "force": False, "interpret": True}},
    "concepts": {"type": "bool", "default": False, "label": "Learn individual words", "trait": "h3_blocks",
                 "hint": "Explore different interpretations for individual words. Ratings guide those words across prompts. The shared reading still guides the whole scene.",
                 "when": {"enabled": True, "force": False, "interpret": True}},
    "reader_adapter": {"type": "bool", "default": False, "label": "Train prompt reader", "trait": "h3_blocks",
                       "hint": "Learn a small adjustment after H3 reads the prompt. Repeated movement reduces the influence of past ratings while exploration tries new weights. Reset separately in Taste files.",
                       "when": {"enabled": True, "force": False, "interpret": True}},
    "evolve_chunks": {"type": "bool", "default": False, "label": "Vary interpretation during Streaming", "trait": "h3_blocks",
                     "hint": "Gently vary the selected direction over successive chunks. Zero exploration holds it fixed.",
                     "when": {"enabled": True, "force": False, "interpret": True}},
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
