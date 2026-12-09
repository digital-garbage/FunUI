"""Token merging: inside each middle block of H3, similar picture tokens share one computation of the big matrix products.

Training-free, after ToMe (Bolya et al., arXiv 2210.09461), ToMeSD (arXiv 2303.17604) and ToDo (arXiv 2402.13573). Each block, the picture
tokens are cut into small windows (2x2 neighbours, and the same spots in the next latent frame); in each window one token is kept and the
others most like it (by their normalised features) are averaged into it. The q/k/v and output projections and the MLP then run on the
smaller set, and every merged token gets its keeper's answer back. Attention itself still runs over every token at its own place (so the
attention choices and sparse kernels work as before); only the projections and the MLP shrink, which are about three quarters of a step.
Sound, text, references and condition frames are never merged. The first two and the last three blocks are left alone.
"""

CONTRACT = 2
ID = "token_merge"
TITLE = "Token merging"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["block"]
SWITCH = "enabled"

_ON = {"enabled": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Token merging",
                "hint": "Faster steps: picture tokens that look alike share one pass through the big layers. Some loss of fine detail."},
    "amount": {"type": "float", "default": 0.3, "min": 0.05, "max": 0.75, "step": 0.05, "label": "Merge amount", "ui": "slider",
               "hint": "The share of picture tokens merged into a neighbour. 0.3 saves roughly a fifth of each step; more is faster and softer.",
               "when": _ON},
    "temporal": {"type": "bool", "default": True, "label": "Merge across frames",
                 "hint": "Windows also take the same spot in the next latent frame (2x2x2 instead of 2x2), so still areas merge more.", "when": _ON},
}
