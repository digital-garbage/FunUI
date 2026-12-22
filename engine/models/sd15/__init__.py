"""Stable Diffusion 1.5: the small picture model every FunUI server can run, also on a CPU.

The declaration below is all the client and the plan compiler read; the weights
and the run itself live in `server.py`, imported only on the server.
"""

CONTRACT = 2
FAMILY = "sd15"
TITLE = "Stable Diffusion 1.5"
TRAITS = ("picture_stream", "cfg", "negative_prompt")
# One checkpoint file holds the denoiser, the text encoder and the image autoencoder.
COMPONENTS = ("denoiser",)
OUTPUTS = ("picture",)
BASELINE = {
    "needs": ["prompt", "size"],
    "defaults": {"width": 512, "height": 512, "size_grid": [8, 64, 2048], "length": 1, "fps": 1,
                 "steps": 20, "cfg": 7.0, "sampler": "euler", "schedule": "normal"},
}
MODES = {}
