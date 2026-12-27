"""How MiniMax H3 understands the words it was given, and how strongly it works on them. The words themselves never change.

Understanding: the text encoder reads left to right, so the first words are read without the rest; "How the prompt is read" can keep the
second of two readings, where every word knows the whole prompt. Inside the video model the words pick up what the clip is becoming, and
each step starts again without it; "Words remember the last step" gives that back to them at the start of the next step.

Strength: two places inside the video model take part. Its token refiner (two small layers) turns the encoder's output into what the blocks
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
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream", "h3_blocks"]
HOOKS = []
SWITCH = "enabled"


def _dial(label, hint):
    return {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "label": label, "ui": "slider", "hint": hint,
            "when": {"enabled": True}}


SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Text reading",
                "hint": "Changes how the model works on your words. Move one slider at a time and compare with the same seed. While Attention steering is on, your ratings move the three text dials unless you set one here. Almost no extra time."},
    "reading": {"type": "enum", "default": "once", "label": "How the prompt is read", "options": [
        {"value": "once", "label": "Once"}, {"value": "twice", "label": "Twice"}, {"value": "imagine", "label": "Twice, imagining the scene"},
        {"value": "at_once", "label": "All words at once"}],
        "hint": "Twice: every word is understood with the whole prompt in mind. Imagining the scene: also with what naturally happens around the action. "
                "All words at once: the reader was not trained for it, so it may break the clip. Your prompt stays as written.", "when": {"enabled": True}},
    "unstamp": {"type": "bool", "default": False, "label": "Remove the repeat stamp",
                "hint": "Reading the prompt twice marks every word as repeated text, and the clip may speak your prompt aloud. This takes the mark out again.",
                "when": {"enabled": True, "reading": ["twice", "imagine"]}},
    "memory": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Words remember the last step", "ui": "slider",
               "hint": "Carries what your words picked up from the clip into the next step. 0 = every step starts fresh. Start around 0.2.",
               "when": {"enabled": True}},
    "translator": _dial("Translator strength", "The first layers that read your words. 0 = as usual, -1 = skipped, 1 = twice as strong."),
    "early": _dial("Text dial, early blocks", "How much the first third of the model updates your words. 0 = as usual, -1 = not at all, 1 = twice as much."),
    "middle": _dial("Text dial, middle blocks", "The same for the middle third of the model. 0 = as usual."),
    "late": _dial("Text dial, late blocks", "The same for the last third of the model. 0 = as usual."),
}
