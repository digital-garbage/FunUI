"""PTD few-step adapters for MiniMax-H3: 4 to 8 hops instead of a long schedule, with no CFG.

Ported from v5 (ComfyUI-PTD by EPFL VITA Lab, ComfyUI-MiniMaxH3-PTD by taobao-content-ai, via ComfyUI-PTD-Compact by Nynxz, all
Apache-2.0). A PTD file is not a LoRA: it holds one set of experts per hop, and the sampler must visit exactly the hop times it was
trained at. Switching this on loads the file, puts the experts beside the layers for this run only (the model's own weights are never
changed) and runs Euler over the file's hop times, whatever sampler and steps are chosen. Ordinary LoRAs stack with it.
Loads the EPFL fl2va releases and the taobao-content-ai Ref2VA releases, as bf16 or as the smaller int8 files.
Block arithmetic is the model's own fused one (the v5 "fast" blocks); only the rounding differs from the training arithmetic.
"""
from . import server  # noqa: F401
