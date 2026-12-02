"""Compile the model: PyTorch's compiler fuses the small steps (norm, rope, modulation, gate) inside each block of the denoiser into fewer GPU kernels.

Opt-in. The first generation (and the first one at each new picture size) waits for the compile, a minute or more; after that
each step is a little faster. Needs an NVIDIA card with Triton; where the compile fails the run goes on without it and says so.
"""

CONTRACT = 2
ID = "compile_model"
TITLE = "Compile the model"
SIDE = "server"
STATION = "load"
MOUNT = "station.compile_model"
CATEGORY = "system"
STATUS = "experimental"
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Compile the model",
                "hint": "Faster steps after a slow first run at each picture size. Needs an NVIDIA card with Triton. If compiling fails the run goes on without it."},
}
