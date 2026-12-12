"""Alternating prompts: what an `[A|B]` in the prompt means for the run.

Ported from v5. `[A|B]` gives the run two prompts, A and B, each holding only its own option. The main prompt is read on every step that has
no option assigned: "A while B" (default), "A B", only A or only B. With "Read A and B separately" on (off by default) two more things
use them: the per-step fields (the steps that read only A and the steps that read only B, one model call per step as usual) and Step
merging (its merged steps answer A and B separately and mix the answers). A step named in Step merging is answered by both options
whatever is set here. Needs Prompt markup.
"""

CONTRACT = 2
ID = "prompt_alternatives"
TITLE = "Alternating prompts"
SIDE = "server"
STATION = "prepare"
MOUNT = "settings.general"
CATEGORY = "conditioning"
FAMILY = "Prompt"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = []

SETTINGS = {
    "separate": {"type": "bool", "default": False, "label": "Read A and B separately",
                 "hint": "Lets steps read A or B alone, and Step merging answer both. Off: [A|B] only shapes the main prompt."},
    "main": {"type": "enum", "default": "while", "options": [
        {"value": "while", "label": "A while B"}, {"value": "space", "label": "A B"},
        {"value": "first", "label": "Only A"}, {"value": "second", "label": "Only B"}],
        "label": "Main prompt reads", "hint": "What the prompt says on steps that read neither option alone."},
    "a_steps": {"type": "text", "default": "", "label": "Steps that read only A",
                "hint": "Step numbers from 1, e.g. 1-2 or 1,4. Needs [A|B] in the prompt and the switch above.", "when": {"separate": True}},
    "b_steps": {"type": "text", "default": "", "label": "Steps that read only B",
                "hint": "Step numbers from 1, e.g. 3-5. A step in both fields reads A.", "when": {"separate": True}},
}
