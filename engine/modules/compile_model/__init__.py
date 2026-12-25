"""Compile the model: PyTorch's compiler fuses the small steps (norm, rope, modulation, gate) inside each block of the denoiser into fewer GPU kernels.

Opt-in. The first generation waits for the compile, a minute or more (a new picture size can need more compiling); after that
each step is a little faster. Needs an NVIDIA card with Triton; where the compile fails the run goes on without it and says so.
"""

CONTRACT = 2
ID = "compile_model"
TITLE = "Compile the model"
SIDE = "server"
STATION = "load"
MOUNT = "station.compile_model"
REQUIRES = ["start_picture"]          # the H3 models: the pieces it compiles are part of their denoiser, which SD 1.5 does not use
CATEGORY = "model"
STATUS = "experimental"
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Compile the model",
                "hint": "Fuses the small steps of each block (norm, rope, modulation, gate) into fewer GPU kernels: faster steps after a slow first run while it compiles. Needs an NVIDIA card with Triton. If compiling fails the run goes on without it."},
}
