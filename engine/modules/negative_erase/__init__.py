"""Negative erase: H3 runs at CFG 1, so the negative prompt does nothing; this takes its direction out of the positive prompt's words.

Ported from v5. The negative prompt is pooled to one unit direction and that component is removed from each positive word. Projection,
not subtraction: `h - a*(h.n)n` touches only the part of a word that lies along the negative (a word at right angles is untouched,
and a=1 leaves exactly none of it). Whether a plain sentence has a clean linear presence in the encoder is unproven: nouns ("a hat")
should work better than adjectives ("ugly"). Needs a negative prompt. Off at strength 0.
"""

CONTRACT = 2
ID = "negative_erase"
TITLE = "Negative erase"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.prompt"
CATEGORY = "conditioning"
STATUS = "experimental"
REQUIRES = ["negative_prompt"]
HOOKS = []
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Use the negative prompt by erasing it",
                "hint": "Gives the negative prompt a job at CFG 1: its direction is taken out of the positive prompt's words. Needs a negative prompt."},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "label": "Strength", "ui": "slider",
                 "hint": "Project out: how much of the negative's direction is taken out of each word (1 = all of it). Push away: how far each word is pushed, as a share of its own size.", "when": {"enabled": True}},
    "mode": {"type": "enum", "default": "project", "options": [{"value": "project", "label": "Project out"}, {"value": "subtract", "label": "Push away"}],
             "label": "How", "ui": "segmented",
             "hint": "Project out: removes what the negative describes from each word. Push away: pushes each word away from the negative.",
             "when": {"enabled": True}},
    "keep_size": {"type": "bool", "default": True, "label": "Keep each word's size",
                  "hint": "Put each word back on its original size (scaled up by at most 2x), changing its direction only.", "when": {"enabled": True}},
}
