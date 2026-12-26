"""Two stages: the first steps of a run on a smaller picture, the last steps at the full size.

The shot's layout and motion are decided in the first steps, when the picture is still
mostly noise, and a smaller picture decides them nearly as well for a fraction of the work. So the
schedule is cut in two: the first steps run on a picture scaled down, the model's clean guess at that
point is enlarged to the full size (by a plain filter, or by a latent upscaler that adds learned detail),
and the remaining steps finish there. This is the cross-resolution schedule of NVIDIA's Sol-H3
(arXiv 2609.35110). The model runs the stages itself; this module says how.
"""

from shared.samplers import H3_SAMPLERS, H3_SCHEDULERS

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
_SAMPLING = {"enabled": True, "finish_by": "sampling"}
_STEPPE = {"enabled": True, "finish_by": "steppe"}
_C2S = {"enabled": True, "finish_by": "c2s"}


def _choices(names):
    return [{"value": "", "label": "Same as the first stage"}] + [{"value": name, "label": name} for name in names]


SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Two stages",
                "hint": "Runs the first steps on a smaller picture and the last at full size: cheaper steps, same final size."},
    "finish_by": {"type": "enum", "default": "sampling", "options": [
        {"value": "sampling", "label": "More sampling steps"}, {"value": "steppe", "label": "Steppe upscaler"},
        {"value": "c2s", "label": "Growing picture"}],
        "label": "Finish at full size by",
        "hint": "More sampling steps: the last steps run at full size. Steppe upscaler: the whole clip is drawn at half the project size and "
                "Steppe brings it to the project size (and, if you want, twice the frame rate), with no second sampling. Growing picture: the picture "
                "starts small and grows a little at a time, so fine detail is added step by step. Experimental.",
        "when": _ON},
    # More sampling steps
    "size": {"type": "float", "default": 0.7, "min": 0.4, "max": 0.95, "step": 0.01, "label": "First stage size",
             "ui": "slider", "hint": "Share of the full width and height. 0.7 is about half the work per step.", "when": _SAMPLING},
    "steps": {"type": "int", "default": 2, "min": 1, "max": 100, "step": 1, "label": "Steps in the first stage",
              "hint": "The steps here and at the full size are the run (4 and 3 make 7 calls). The run's own Steps only "
                      "shape the schedule.", "when": _SAMPLING},
    "refine_steps": {"type": "int", "default": 3, "min": 1, "max": 100, "step": 1, "label": "Steps at the full size",
                     "hint": "The steps run at the full size, after the first stage.", "when": _SAMPLING},
    "sampler2": {"type": "enum", "default": "", "options": _choices(H3_SAMPLERS),
        "label": "Sampler for the full size", "hint": "Another sampler for the last steps. Not used with Few-step, which brings its own.", "when": _SAMPLING},
    "scheduler2": {"type": "enum", "default": "", "options": _choices(H3_SCHEDULERS),
        "label": "Scheduler for the full size",
        "hint": "Another scheduler for the last steps. If it cannot join the hand-over, the first stage's is used and "
                "the Log says so. Not used with Few-step, which brings its own.", "when": _SAMPLING},
    "resize": {"type": "enum", "default": "spectral", "options": [
        {"value": "bicubic", "label": "Bicubic"}, {"value": "mitchell", "label": "Mitchell"},
        {"value": "catmull-rom", "label": "Catmull-Rom"}, {"value": "lanczos", "label": "Lanczos"},
        {"value": "bislerp", "label": "Bislerp"}, {"value": "bilinear", "label": "Bilinear"},
        {"value": "area", "label": "Area"}, {"value": "nearest-exact", "label": "Nearest-exact"},
        {"value": "upscaler", "label": "Latent upscaler"}, {"value": "spectral", "label": "Spectral (SPEED)"}],
        "label": "How the hand-over is enlarged",
        "hint": "Plain methods are free. Latent upscaler adds learned detail instead of blur, for one small extra pass. Spectral grows the "
                "noisy picture itself: its frequencies stay, the new finer ones start as noise at the same level, and the full size starts "
                "at the matching noise level (Noise added at the hand-over and Start the full size at noise level are then not used). With Finish the video in "
                "the first stage there is no noise left to grow, so Bicubic is used.",
        "when": _SAMPLING},
    "upscaler": {"type": "model", "kind": "upscaler", "default": "", "label": "Latent upscaler file",
                 "hint": "The model's own latent upscaler, from the latent_upscale_models folder. With LTX's x2 file, set First stage size to 0.5.",
                 "when": {"enabled": True, "finish_by": "sampling", "resize": "upscaler"}},
    "back_up": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
                "label": "Noise added at the hand-over",
                "hint": "How far back the full-size stage starts. 0: where stage one stopped. Higher: more fresh noise, "
                        "which can redraw soft or doubled outlines.", "when": _SAMPLING},
    "start_sigma": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
                    "label": "Start the full size at noise level",
                    "hint": "The noise level the full-size stage starts from, for a LoRA made to begin there (a refine "
                            "LoRA: 0.6). 0 uses the setting above.", "when": _SAMPLING},
    "finish_first": {"type": "bool", "default": False, "label": "Finish the video in the first stage",
                     "hint": "The first stage runs the whole schedule and makes a finished small video; the full size "
                             "refines it. Off: the schedule is cut at the hand-over.", "when": _SAMPLING},
    "shrink_references": {"type": "bool", "default": True, "label": "Smaller reference pictures in the first stage",
                          "hint": "The first stage shows the model the reference pictures at its own smaller size: much cheaper steps with several "
                                  "references. The full-size steps use them at the full size. Off: full size in both.", "when": _SAMPLING},
    # Steppe upscaler
    "steppe_file": {"type": "model", "kind": "upscaler", "default": "", "label": "Steppe model file",
                    "hint": "steppe_h3_video_259M_4step (fast) or _base (best quality) from TensorForger/Steppe-H3-Video, in latent_upscale_models.",
                    "when": _STEPPE},
    "steppe_size": {"type": "bool", "default": True, "label": "Draw at half size, Steppe doubles it",
                    "hint": "The project's size is the final size: the clip is drawn at half of it and Steppe brings it to that size, not twice it.", "when": _STEPPE},
    "steppe_steps": {"type": "int", "default": 0, "min": 0, "max": 200, "step": 1, "label": "Steppe steps",
                     "hint": "0 uses the model's own number (4 for the four-step file, 30 for the base).", "when": _STEPPE},
    "steppe_sharpness": {"type": "float", "default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05, "ui": "slider", "label": "Sharpness",
                         "hint": "How much fine detail the upscaler adds, 0 to 1. -1 leaves it to the model.", "when": _STEPPE},
    "steppe_frames": {"type": "bool", "default": False, "label": "Double the frame rate",
                      "hint": "Makes twice as many frames and saves at twice the rate (48 a second), instead of an interpolation pass. "
                              "Needs a clip of at least 22 frames.", "when": _STEPPE},
    # Growing picture
    "c2s_size": {"type": "float", "default": 0.6, "min": 0.3, "max": 1.0, "step": 0.01, "ui": "slider", "label": "Smallest size",
                 "hint": "How small the picture starts, as a share of the full width and height. Lower is faster but can lose detail.", "when": _C2S},
    "c2s_frames": {"type": "bool", "default": False, "label": "Fewer frames in early steps",
                   "hint": "Early steps also use fewer frames (the clip's length and sound sync stay). Faster, but can leave frames repeating in pairs.",
                   "when": _C2S},
    "c2s_frames_size": {"type": "float", "default": 0.5, "min": 0.25, "max": 1.0, "step": 0.01, "ui": "slider", "label": "Fewest frames",
                        "hint": "How few frames the early steps start with, as a share of all frames.",
                        "when": {"enabled": True, "finish_by": "c2s", "c2s_frames": True}},
    "c2s_delta": {"type": "float", "default": 0.05, "min": 0.0005, "max": 0.2, "step": 0.0005, "label": "Growth tolerance",
                  "hint": "Lower: the picture reaches full size sooner (more detail, slower). Higher: it stays small longer "
                          "(faster, softer). 0.05 suits few-step models; 0.005 suits 30 steps or more.", "when": _C2S},
    "c2s_spectrum": {"type": "enum", "default": "paper", "options": [
        {"value": "paper", "label": "Standard"}, {"value": "learned", "label": "Learned from my videos"}],
        "label": "Growth timing", "hint": "How fast the picture grows to full size. Standard: full size by the middle of the run, the safe choice. "
                "Learned: timed from your past videos; it tends to stay small too long and can ruin the video.", "when": _C2S},
    "c2s_window": {"type": "bool", "default": False, "label": "Shrinking attention window",
                   "hint": "In later steps each part of the picture looks only at its neighbourhood instead of the whole frame. "
                           "Replaces SLA on those steps. Usually slower than SLA and can ruin the video.", "when": _C2S},
    "c2s_eta": {"type": "float", "default": 0.1, "min": 0.01, "max": 0.9, "step": 0.01, "label": "Neighbourhood tightness",
                "hint": "Higher: smaller neighbourhoods, faster but more local. 0.1 is the usual value.",
                "when": {"enabled": True, "finish_by": "c2s", "c2s_window": True}},
}
