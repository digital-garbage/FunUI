"""ALG: stop an image-to-video model copying its anchor frame.

Ported from v5. An image-to-video model is shown a sharp reference at step 0 and can satisfy the objective by barely
moving: the result matches the reference and hardly animates. ALG (arXiv 2506.08456) low-passes the anchor for the early,
high-sigma steps, removing the detail that shortcut depends on, and puts the sharp anchor back once sigma drops so the later
steps still resolve real detail. Here the anchor is the start (or last) picture H3 pins in its conditioning; each model call
whose noise level is above the threshold sees the blurred copy.
"""

CONTRACT = 2
ID = "alg"
TITLE = "Anchor de-staticking"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Loosen the starting image",
                "hint": "Stops a pinned start (or last) picture from holding the whole clip still: while the noise is high the model sees a blurred copy of it."},
    "strength": {"type": "float", "default": 4.0, "min": 1.0, "max": 16.0, "step": 0.5, "label": "How much", "ui": "slider",
                 "hint": "Higher frees up more motion and keeps less of the original detail.", "when": {"enabled": True}},
    "until_sigma": {"type": "float", "default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Sharp again at noise", "ui": "slider",
                    "hint": "The blurred start is used until the noise falls to this level (1 = full noise, 0 = clean). Lower keeps it blurred for longer; 1 never blurs.",
                    "when": {"enabled": True}},
}
