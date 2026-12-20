"""Adjust prompt and previous-frame attention together in H3 blocks 10 through 45 throughout sampling."""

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
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Attention steering",
                "hint": "Uses ratings, prompt similarity and motion patterns to choose attention settings for this model. "
                        "Variability feedback adjusts how widely it explores. Experimental."},
}

# Both directions can vary independently. Include single-control trials too.
TRIALS = (START, (-.03, .03), (.03, -.03), (-.03, -.03),
          (.06, 0.), (0., .06), (-.06, 0.), (0., -.06),
          (.06, .06), (-.06, .06), (.06, -.06), (-.06, -.06))
