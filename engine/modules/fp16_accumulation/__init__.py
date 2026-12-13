"""fp16 accumulation: half-precision matrix products add up in half precision too.

Ported from v5. A little faster on cards that support it, with a small quality trade-off. Needs a PyTorch with the
`allow_fp16_accumulation` switch (2.7 and newer) and a card; where it is missing the run goes on without and says so.
"""

CONTRACT = 2
ID = "fp16_accumulation"
TITLE = "fp16 accumulation"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "proven"
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "fp16 accumulation",
                "hint": "Speeds up half-precision maths slightly, with a small quality trade-off. Only does anything when the model computes in fp16 (set precision to fp16 on the Model step in Settings ▸ Models & Pipeline). Needs a recent PyTorch and a GPU that supports it."},
}
