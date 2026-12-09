"""Few-step adapters for MiniMax-H3: the whole picture in 2 to 8 steps with no CFG, from a distilled adapter file.

Three kinds of file, one switch: pi-H3 (Lakonik's 2 or 4 step adapters), PTD (EPFL's and taobao's hop adapters) and AnyFlow 2.0
(NVIDIA's 4 step LoRAs). Each is not a plain LoRA: it brings its own noise levels, so the chosen sampler and steps are not used,
and it was trained without the other enhancements. Ordinary LoRAs stack with it. Details of each file kind are in its folder.
"""

CONTRACT = 2
ID = "few_step"
TITLE = "Few-step"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["audio_stream"]
HOOKS = ["schedule", "model_call"]
SWITCH = "enabled"

_ON = {"enabled": True}
_PI = {"enabled": True, "mode": "pi_h3"}
_PTD = {"enabled": True, "mode": "ptd"}
_ANY = {"enabled": True, "mode": "anyflow"}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Few-step",
                "hint": "Renders in the adapter's own few steps without CFG. Use the base it was trained on, with turbo LoRAs off."},
    "mode": {"type": "enum", "default": "pi_h3", "ui": "segmented", "label": "Adapter kind", "options": [
        {"value": "pi_h3", "label": "pi-H3"}, {"value": "ptd", "label": "PTD"}, {"value": "anyflow", "label": "AnyFlow 2"}],
             "hint": "pi-H3: Lakonik's 2 or 4 step adapters, from the pi_h3 folder. PTD: 4 to 8 hops, from the ptd folder. "
                     "AnyFlow 2: NVIDIA's 4 step LoRAs, picked from the loras folder.", "when": _ON},
    "pi_adapter": {"type": "model", "kind": "pi_adapter", "default": "", "label": "pi-H3 adapter file",
                   "hint": "A pi_h3 2 or 4 step adapter from the pi_h3 folder. Made for the stock FL2VA base; on a merged model lower the strength.",
                   "when": _PI},
    "pi_strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Adapter strength", "ui": "slider",
                    "hint": "1 = the file as trained. Lower blends it with your model's own weights; try it on a merged or finetuned model.",
                    "when": _PI},
    "pi_sound_strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Sound strength", "ui": "slider",
                          "hint": "The same blend for the sound's own output layer. Lower it if the sound comes out twisted while the picture is right.",
                          "when": _PI},
    "pi_steps": {"type": "enum", "default": "auto", "label": "Steps",
                 "options": [{"value": "auto", "label": "From the file name"}, {"value": "2", "label": "2 steps"}, {"value": "4", "label": "4 steps"}],
                 "hint": "How many steps to run. Use the count the file was trained for; the file name says it.", "when": _PI},
    "ptd_adapter": {"type": "model", "kind": "ptd_adapter", "default": "", "label": "PTD adapter file",
                    "hint": "A PTD file from the ptd folder.", "when": _PTD},
    "anyflow_adapter": {"type": "model", "kind": "lora", "default": "", "label": "AnyFlow 2 file",
                        "hint": "The AnyFlow 2 file for your model: Ref2VA or T2VA. It brings its own 4 steps and last-step size.", "when": _ANY},
    "anyflow_strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05, "label": "Adapter strength", "ui": "slider",
                         "hint": "1 = the file as trained. It scales the whole adapter, the output heads too.", "when": _ANY},
}
