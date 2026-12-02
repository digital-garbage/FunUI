"""Two stages: the first steps of a run on a smaller picture, the last steps at the full size.

Ported from v5. The shot's layout and motion are decided in the first steps, when the picture is still
mostly noise, and a smaller picture decides them nearly as well for a fraction of the work. So the
schedule is cut in two: the first steps run on a picture scaled down, the model's clean guess at that
point is enlarged to the full size (by a plain filter, or by a latent upscaler that adds learned detail),
and the remaining steps finish there. This is the cross-resolution schedule of NVIDIA's Sol-H3
(arXiv 2609.35110). The model runs the stages itself; this module says how.
"""

CONTRACT = 2
ID = "two_stage"
TITLE = "Two stages"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["stages"]
SWITCH = "enabled"

_ON = {"enabled": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Two stages",
                "hint": "Runs the first steps on a smaller picture and the last at full size: cheaper steps, same final size."},
    "size": {"type": "float", "default": 0.7, "min": 0.4, "max": 0.95, "step": 0.05, "label": "First stage size",
             "ui": "slider", "hint": "Share of the full width and height. 0.7 is about half the work per step.", "when": _ON},
    "steps": {"type": "int", "default": 2, "min": 1, "max": 100, "step": 1, "label": "Steps in the first stage",
              "hint": "The steps here and at the full size are the run (4 and 3 make 7 calls). The run's own Steps only "
                      "shape the schedule.", "when": _ON},
    "refine_steps": {"type": "int", "default": 3, "min": 1, "max": 100, "step": 1, "label": "Steps at the full size",
                     "hint": "The steps run at the full size, after the first stage.", "when": _ON},
    "shrink_references": {"type": "bool", "default": True, "label": "Smaller reference pictures in the first stage",
                          "hint": "The first stage shows the model the reference pictures at its own smaller size: much cheaper steps with several "
                                  "references. The full-size steps use them at the full size. Off: full size in both.", "when": _ON},
    "finish_first": {"type": "bool", "default": False, "label": "Finish the video in the first stage",
                     "hint": "The first stage runs the whole schedule and makes a finished small video; the full size "
                             "refines it. Off: the schedule is cut at the hand-over.", "when": _ON},
    "back_up": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
                "label": "Noise added at the hand-over",
                "hint": "How far back the full-size stage starts. 0: where stage one stopped. Higher: more fresh noise, "
                        "which can redraw soft or doubled outlines.", "when": _ON},
    "start_sigma": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
                    "label": "Start the full size at noise level",
                    "hint": "The noise level the full-size stage starts from, for a LoRA made to begin there (a refine "
                            "LoRA: 0.6). 0 uses the setting above.", "when": _ON},
    "resize": {"type": "enum", "default": "bicubic", "options": [
        {"value": "bicubic", "label": "Bicubic"}, {"value": "mitchell", "label": "Mitchell"},
        {"value": "catmull-rom", "label": "Catmull-Rom"}, {"value": "lanczos", "label": "Lanczos"},
        {"value": "bislerp", "label": "Bislerp"}, {"value": "bilinear", "label": "Bilinear"},
        {"value": "area", "label": "Area"}, {"value": "nearest-exact", "label": "Nearest-exact"},
        {"value": "upscaler", "label": "Latent upscaler"}],
        "label": "How the hand-over is enlarged",
        "hint": "Plain methods are free. Latent upscaler adds learned detail instead of blur, for one small extra pass.",
        "when": _ON},
    "upscaler": {"type": "model", "kind": "upscaler", "default": "", "label": "Latent upscaler file",
                 "hint": "MiniMax H3's latent upscaler (latent_upscale_models).",
                 "when": {"enabled": True, "resize": "upscaler"}},
    "sampler2": {"type": "enum", "default": "", "options": [
        {"value": "", "label": "Same as the first stage"}, {"value": "euler", "label": "euler"},
        {"value": "dpmpp_2m", "label": "dpmpp_2m"}],
        "label": "Sampler for the full size", "hint": "Another sampler for the last steps.", "when": _ON},
    "scheduler2": {"type": "enum", "default": "", "options": [
        {"value": "", "label": "Same as the first stage"}, {"value": "normal", "label": "normal"},
        {"value": "karras", "label": "karras"}, {"value": "simple", "label": "simple"}],
        "label": "Scheduler for the full size",
        "hint": "Another scheduler for the last steps. If it cannot join the hand-over, the first stage's is used and "
                "the Log says so.", "when": _ON},
}
