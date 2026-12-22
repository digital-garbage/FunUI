"""LoRA: up to eight LoRA files on the model, and optionally its text encoder, in order.

Ported from v5's LoRA loader. With no file picked it is inactive: the job runs without it. The weights of the model are never changed: each LoRA rides beside the layers
it names for one run and is gone after it, so a quantized model stays quantized and nothing is ever undone.
"""

CONTRACT = 2
ID = "lora"
TITLE = "LoRA"
SIDE = "server"
STATION = "load"
MOUNT = "station.lora"
CATEGORY = "model"
STATUS = "experimental"

MAX = 8


def _slot(n):
    when = {"count": list(range(n, MAX + 1))} if n > 1 else None
    extra = {"when": when} if when else {}
    return {
        f"file_{n}": {"type": "model", "kind": "lora", "default": "", "label": f"LoRA {n}",
                      "hint": "None leaves the model untouched." if n == 1 else "Applied after the ones above it.", **extra},
        f"strength_{n}": {"type": "float", "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "label": "Strength",
                          "hint": "How strongly it changes the model. 0 = not at all, negative = the opposite.", **extra},
        f"text_strength_{n}": {"type": "float", "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                               "label": "Text encoder strength",
                               "hint": "How strongly it changes the text encoder, for LoRAs that train it too.", **extra},
        f"stage_{n}": {"type": "enum", "default": "Both", "label": "Applies to",
                       "options": [{"value": v, "label": v} for v in ("Both", "First", "Second")],
                       "hint": "With Two stages: First = only the smaller picture, Second = only the full-size steps (a refine LoRA). Both = the whole run. A First or Second LoRA does nothing when Two stages is off.", **extra},
    }


SETTINGS = {
    "count": {"type": "enum", "default": 1, "label": "How many", "hint": "How many LoRA files are used together in this run.",
              "options": [{"value": n, "label": str(n)} for n in range(1, MAX + 1)]},
}
for _n in range(1, MAX + 1):
    SETTINGS.update(_slot(_n))
# it applies to every file above
SETTINGS["merge"] = {"type": "bool", "default": False, "label": "Merge into the weights",
                     "hint": "Folds the LoRAs into the int8 weights, so sampling runs at the speed of a run without LoRAs. The first run with a new set of files and strengths takes several seconds to merge; the next runs with the same set keep the merge. The weights are rounded again, so the look can shift slightly. Only int8 weights; other layers use the normal way. Not for LoRAs set to First or Second."}
