"""Codec pruning: reference pictures and clips reach the model with most of their tokens left out.

Written from the CodecOPSD paper (Wang, Blackburn-Matzen, Saha, Gadelha and Cheng, arXiv 2611.31184). Each reference is re-encoded with x264 on the CPU and
the tokens the codec spends neither motion nor detail on (a still background, flat areas) are dropped before the model reads them. The kept
tokens keep their places, so the model still knows where each one came from. A clip drops 70% of its tokens, a picture whatever is flat.
Meant for the CodecOPSD LoRA, which was trained on tokens chosen by the same rule (pick it in LoRA; it then acts on the reference tokens only).
The choice here is FunUI's own reading of that rule: nearly the same tokens for pictures and calm clips, less so when the whole view moves fast.
Without that LoRA it is training-free and works best on pictures. Tokens are 32 x 32 pixels.
"""

CONTRACT = 2
ID = "codec_pruning"
TITLE = "Codec pruning"
SIDE = "server"
STATION = "prepare"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = []
SWITCH = "enabled"

_ON = {"enabled": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Codec pruning",
                "hint": "Leaves the tokens of the reference pictures and clips that a video codec finds static or flat out of every step, so the references cost less. "
                        "Meant for the CodecOPSD LoRA; without it the picture can change, most for clips."},
    "clip_drop": {"type": "float", "default": 0.7, "min": 0.3, "max": 0.9, "step": 0.05, "label": "Clip tokens left out", "ui": "slider",
                  "hint": "The share of a reference clip's tokens left out. 0.7 is what the CodecOPSD LoRA was trained with.",
                  "when": _ON},
    "pictures": {"type": "bool", "default": True, "label": "Prune pictures too",
                 "hint": "Reference pictures lose their flat areas as well. Off: only clips are pruned.", "when": _ON},
}
