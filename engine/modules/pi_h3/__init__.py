"""pi-H3: MiniMax H3 in 2 or 4 steps, from Lakonik's distilled adapters, with no CFG.

Ported from v5 (Hansheng Chen's pi-H3 and ComfyUI-piFlow, Apache-2.0). A pi-H3 file is not a plain LoRA: it holds rank-64
pairs for the attention output and feed-forward layers of every block AND whole replacement tensors. Switching this on
puts it beside the layers for this run only (the model's own weights are never changed), sets the video and sound shifts
the file was trained with, and runs Euler over the file's own 2 or 4 noise levels, whatever sampler and steps are chosen.
A DWD file (its last step writes the pixels itself) also brings a pixel head: the last step's hidden states become the picture and the video VAE is skipped.
"""

CONTRACT = 2
ID = "pi_h3"
TITLE = "pi-H3 few-step"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["audio_stream"]
HOOKS = ["schedule"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Few-step pi-H3",
                "hint": "Renders in the adapter's own 2 or 4 steps without CFG. Made for the stock FL2VA base; on a merged model lower the strength."},
    "adapter": {"type": "model", "kind": "pi_adapter", "default": "", "label": "pi-H3 adapter file",
                "hint": "A pi_h3 2 or 4 step adapter from the pi_h3 folder.", "when": {"enabled": True}},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Adapter strength", "ui": "slider",
                 "hint": "1 = the file as trained. Lower blends it with your model's own weights; try it on a merged or finetuned model.",
                 "when": {"enabled": True}},
    "sound_strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Sound strength", "ui": "slider",
                       "hint": "The same blend for the sound's own output layer. Lower it if the sound comes out twisted while the picture is right.",
                       "when": {"enabled": True}},
    "steps": {"type": "enum", "default": "auto",
              "options": [{"value": "auto", "label": "From the file name"}, {"value": "2", "label": "2 steps"}, {"value": "4", "label": "4 steps"}],
              "label": "Steps", "hint": "How many steps to run. Use the count the file was trained for; the file name says it.",
              "when": {"enabled": True}},
}
