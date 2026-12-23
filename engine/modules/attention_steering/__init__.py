"""Lead H3 toward what was liked: ideas a prompt already lights up in its text reader join the prompt (associations.py), and prompt and
previous-frame attention are adjusted together in blocks 10 through 45 throughout sampling."""

CONTRACT = 2
ID = "attention_steering"
TITLE = "Attention steering"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream", "audio_stream", "flow_shift"]
HOOKS = ["attention", "step_after"]
SWITCH = "enabled"

# A small starting bias. The client learns both signed amounts from rated trials.
START = (0.03, 0.03)
BASE_RANGE = .06
MAX_RANGE = .24  # four times the initial range, at most one logit per key
RANGE_STEP = .02


def logit_limit(prompt, temporal):
    return min(1., .25 * max(1., abs(prompt)/BASE_RANGE, abs(temporal)/BASE_RANGE))

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Attention steering",
                "hint": "Adds things, actions, camera moves, looks and sounds that belong with your prompt, and learns from your ratings which kinds to bring back and which to leave out. "
                        "The worker, including a rented GPU server, normally receives up to 2,048 readable phrases from earlier prompts and enabled shortcuts, even ones you have never used. The log names the ideas added. Your prompt stays as it is. Uses up to 2,000 ratings of the model file or Taste key and gives more weight to similar scenes. "
                        "Variability feedback adjusts how widely it explores. Experimental."},
    "ideas_only": {"type": "bool", "default": False, "label": "Ideas only",
                   "hint": "Adds the ideas and nothing else: no pull to the prompt or the previous frame, no change to words or marked regions. "
                           "Ratings still teach which ideas to bring back.", "when": {"enabled": True}},
    "full_dictionary": {"type": "bool", "default": False, "label": "Ideas dictionary", "ui": "toggleButton",
                        "on_label": "Full dictionary on", "off_label": "Read full dictionary",
                        "hint": "From the next generation until switched off, send all eligible phrases from this Taste key and enabled shortcuts to the worker, including a remote one. Wait for all batches before choosing ideas. Large dictionaries take more time and memory.",
                        "when": {"enabled": True}},
    "force": {"type": "bool", "default": False, "label": "Forced strength",
              "hint": "A test of how far steering can go. Uses the two strengths below instead of what your ratings taught, "
                      "adds no ideas, and learns nothing from the clip.", "when": {"enabled": True, "ideas_only": False}},
    "force_prompt": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the prompt",
                     "hint": "Above 0 follows the prompt more, below 0 less. Learned steering stays between -0.24 and 0.24.",
                     "when": {"enabled": True, "ideas_only": False, "force": True}},
    "force_previous": {"type": "float", "default": 0., "min": -8., "max": 8., "step": .02, "ui": "slider", "label": "Pull to the previous frame",
                       "hint": "Above 0 keeps closer to the frame before, below 0 moves away from it. Learned steering stays between -0.24 and 0.24.",
                       "when": {"enabled": True, "ideas_only": False, "force": True}},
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
