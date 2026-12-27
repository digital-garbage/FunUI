"""How strongly MiniMax H3 works on the words it was given, without changing the words or what the text encoder made of them.

Two places inside the video model take part. Its token refiner (two small layers) turns the encoder's output into what the blocks
read; "Translator strength" scales what those layers add. Each block then updates the word rows through gates of their own; the
three text dials scale those gates in the first, middle and last third of the blocks. Picture and sound rows keep their own gates.
At 0 nothing is attached to the model. No extra model calls.
"""

CONTRACT = 2
ID = "text_reading"
TITLE = "Text reading"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "conditioning"
STATUS = "experimental"
REQUIRES = ["video_stream", "h3_blocks"]
HOOKS = []
SWITCH = "enabled"


def _dial(label, hint):
    return {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "label": label, "ui": "slider", "hint": hint,
            "when": {"enabled": True}}


SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Text reading",
                "hint": "Changes how the model works on your words. Move one slider at a time and compare with the same seed. No extra time."},
    "translator": _dial("Translator strength", "The first layers that read your words. 0 = as usual, -1 = skipped, 1 = twice as strong."),
    "early": _dial("Text dial, early blocks", "How much the first third of the model updates your words. 0 = as usual, -1 = not at all, 1 = twice as much."),
    "middle": _dial("Text dial, middle blocks", "The same for the middle third of the model. 0 = as usual."),
    "late": _dial("Text dial, late blocks", "The same for the last third of the model. 0 = as usual."),
}
