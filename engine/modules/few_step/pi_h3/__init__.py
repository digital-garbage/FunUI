"""pi-H3: MiniMax H3 in 2 or 4 steps, from Lakonik's distilled adapters, with no CFG.

From other projects (Hansheng Chen's pi-H3 and ComfyUI-piFlow, Apache-2.0). A pi-H3 file is not a plain LoRA: it holds rank-64
pairs for the attention output and feed-forward layers of every block AND whole replacement tensors. Switching this on
puts it beside the layers for this run only (the model's own weights are never changed), sets the video and sound shifts
the file was trained with, and runs Euler over the file's own 2 or 4 noise levels, whatever sampler and steps are chosen.
A DWD file (its last step writes the pixels itself) also brings a pixel head: the last step's hidden states become the picture and the video VAE is skipped.
"""
from . import adapter, server  # noqa: F401
