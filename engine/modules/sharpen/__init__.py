"""Detail: sharpen or soften what the model is producing, while it produces it.

Ported from v5. An unsharp mask on the guidance DIFFERENCE (the conditioned answer minus the unconditioned one) at every step, so the detail forms
in the picture instead of being filtered afterwards. Above zero it sharpens, below zero it softens. It needs a picture latent with no time axis
and classifier-free guidance, so it is offered on SD1.5 and absent where it could not act.
"""

CONTRACT = 2
ID = "sharpen"
TITLE = "Detail"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "proven"
REQUIRES = ["picture_stream", "cfg"]
HOOKS = ["guidance"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Adjust detail",
                "hint": "Sharpens or softens as the picture forms, not afterwards."},
    # Range set from measurement: 0.4 gives a visibly richer SD1.5 picture that still reads correctly, and 1.2 already blows out the highlights.
    "amount": {"type": "float", "default": 0.4, "min": -1.0, "max": 1.0, "step": 0.05, "label": "Amount", "ui": "slider",
               "hint": "Above zero sharpens, below zero softens.", "when": {"enabled": True}},
    "radius": {"type": "int", "default": 5, "min": 1, "max": 31, "step": 2, "label": "Spread", "ui": "slider",
               "hint": "How far the effect reaches from each detail.", "when": {"enabled": True}},
}
