"""PTD few-step adapters for MiniMax-H3: 4 to 8 hops instead of a long schedule, with no CFG.

Ported from v5 (ComfyUI-PTD by EPFL VITA Lab, ComfyUI-MiniMaxH3-PTD by taobao-content-ai, via ComfyUI-PTD-Compact by Nynxz, all
Apache-2.0). A PTD file is not a LoRA: it holds one set of experts per hop, and the sampler must visit exactly the hop times it was
trained at. Switching this on loads the file, puts the experts beside the layers for this run only (the model's own weights are never
changed) and runs Euler over the file's hop times, whatever sampler and steps are chosen. Ordinary LoRAs stack with it.
Loads the EPFL fl2va releases and the taobao-content-ai Ref2VA releases, as bf16 or as the smaller int8 files.
Block arithmetic is the model's own fused one (the v5 "fast" blocks); only the rounding differs from the training arithmetic.
"""

CONTRACT = 2
ID = "ptd"
TITLE = "PTD few-step"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["audio_stream"]
HOOKS = ["schedule", "model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Few-step PTD",
                "hint": "Renders in the adapter's own 4 to 8 steps without CFG. Use the base it was trained on, with turbo LoRAs off. No second pass."},
    "adapter": {"type": "model", "kind": "ptd_adapter", "default": "", "label": "PTD adapter file",
                "hint": "A PTD file from the ptd folder.", "when": {"enabled": True}},
}
