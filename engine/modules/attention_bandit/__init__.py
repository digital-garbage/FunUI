"""Attention explorer: each run tries a small attention change, and your ratings pick which ones stay.

Ported from v5. The chosen blocks are split by depth into a few groups. Every run, each group draws
one of three softmax temperatures (sharper, as is, looser) from how that group's earlier runs were
rated (Thompson draws). A like makes the change that run used more likely for that group, a dislike
less. How far a change goes learns too. Also learned from the same ratings: prompt focus (a gain on
the prompt's keys), clip regions (four time bands and the sound), and optional layout modes (a fixed
low-rank push on the first step; the idea follows CosPert, arXiv 2611.22318). A combination liked on
this prompt is reused, with some groups re-drawn.

In v6 the draw happens on this computer, from the Taste key's ratings, when the run is sent: the job
request carries the exact changes, and the server only applies them. Needs a Taste key.
Not proven: experimental until it has been rated on a real model.
"""

CONTRACT = 2
ID = "attention_bandit"
TITLE = "Attention explorer"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
FAMILY = "Attention"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["attention"]
SWITCH = "enabled"

_ON = {"enabled": True}
_LAYOUT = {"enabled": True, "layout": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Attention explorer",
                "hint": "Each run tries a small attention change; your ratings decide which ones stay. Needs a Taste key."},
    "mode": {"type": "enum", "default": "learned", "options": [
        {"value": "learned", "label": "Learn from ratings"}, {"value": "manual", "label": "My value"}],
        "label": "How far", "ui": "segmented",
        "hint": "Learn from ratings: each rating nudges the size of a change toward what you liked. My value: you set it below.",
        "when": _ON},
    "range": {"type": "float", "default": 0.2, "min": 0.05, "max": 0.5, "step": 0.05, "label": "Change size",
              "ui": "slider", "hint": "How much sharper or looser a change is. Keep it small.",
              "when": {"enabled": True, "mode": "manual"}},
    "prompt_focus": {"type": "bool", "default": True, "label": "Prompt focus",
                     "hint": "Also learns how strongly each group attends to your prompt, apart from everything else. Not used while 'Change the sound too' is off.",
                     "when": _ON},
    "regions": {"type": "bool", "default": True, "label": "Clip regions",
                "hint": "Also learns the clip's four time bands and its sound separately, so a good part can stay while "
                        "another changes.", "when": _ON},
    "sound": {"type": "bool", "default": True, "label": "Change the sound too",
              "hint": "Off: only the picture's attention changes; the sound is left as the model makes it.", "when": _ON},
    "layout": {"type": "bool", "default": False, "label": "Layout modes",
               "hint": "Also tries one of a few fixed layout pushes on the steps set below (the first by default); your ratings pick which stay.",
               "when": _ON},
    "layout_blocks": {"type": "text", "default": "3-45", "label": "Layout blocks",
                      "hint": "The blocks the layout push goes into, e.g. 3-45.", "when": _LAYOUT},
    "layout_steps": {"type": "text", "default": "1", "label": "Layout steps",
                     "hint": "Step numbers from 1, e.g. 1 or 1-2. The first steps set the layout, so a push there matters most.",
                     "when": _LAYOUT},
    "layout_size": {"type": "float", "default": 0.1, "min": 0.02, "max": 0.3, "step": 0.01, "label": "Layout push",
                    "ui": "slider", "hint": "How strong the push is, as a share of the attention input it changes. Keep it small.",
                    "when": _LAYOUT},
    "blocks": {"type": "text", "default": "2-10,29-46", "label": "Blocks",
               "hint": "e.g. 2-10,29-46. Split by depth into groups that learn separately.", "when": _ON},
}
