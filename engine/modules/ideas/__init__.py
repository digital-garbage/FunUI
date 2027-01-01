"""Ideas: things, actions, camera moves, looks and sounds from the user's own prompts and shortcuts that the text reader links with this
prompt. They join the prompt, or take its place, and ratings decide which of them come back."""

CONTRACT = 2
ID = "ideas"
TITLE = "Ideas"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["idea_reader"]           # a text reader Ideas can ask for states and rows: H3's and LTX's
HOOKS = ["attention", "step_after"]
SWITCH = "enabled"
AFTER = ["attention_steering"]          # it looks for the prompt's words before a prompt made of ideas takes their place
BEFORE = ["sla"]

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Ideas",
                "hint": "Adds things, actions, camera moves, looks and sounds that belong with your prompt, and learns from your ratings which to bring back. "
                        "They come from your earlier prompts and enabled shortcuts, even ones you have never used. "
                        "The worker, including a rented GPU server, normally receives up to 2,048 of these phrases in readable form. The log names the ideas added. "
                        "Works with or without Attention steering. Experimental."},
    "use": {"type": "enum", "default": "add", "label": "How ideas are used", "options": [
        {"value": "add", "label": "Add to your prompt"}, {"value": "beside", "label": "Suggest beside your prompt"}, {"value": "only", "label": "Only ideas"},
        {"value": "exaggerate", "label": "Exaggerate ideas"}, {"value": "switch", "label": "Switch between"}],
        "hint": "Suggest: your prompt is read alone, and ideas only pull on the first steps. Only ideas leaves your prompt out. "
                "Exaggerate also pushes away from it. Switch between takes turns.", "when": {"enabled": True}},
    "beside": {"type": "float", "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, "ui": "slider", "label": "Suggestion strength",
               "hint": "0 leaves ideas out. 1 reads them with your prompt and costs no extra time. Above 1 they get louder, try 2 if you barely see them. Too high breaks the picture.",
               "when": {"enabled": True, "use": "beside"}},
    "beside_steps": {"type": "int", "default": 2, "min": 1, "max": 8, "step": 1, "ui": "slider", "label": "Suggest in the first steps",
                     "hint": "Each of these steps is answered twice, so it takes about twice as long, except at strength 1. The first ones settle what happens.",
                     "when": {"enabled": True, "use": "beside"}},
    "push": {"type": "float", "default": 1.0, "min": 0.25, "max": 4.0, "step": 0.25, "ui": "slider", "label": "Exaggeration",
             "hint": "Higher is stranger and stronger. Too high breaks the picture.", "when": {"enabled": True, "use": "exaggerate"}},
    "first": {"type": "enum", "default": "ideas", "label": "Goes first", "options": [{"value": "ideas", "label": "Ideas"}, {"value": "prompt", "label": "Your prompt"}],
              "hint": "What is read at the first steps, which settle the layout.", "when": {"enabled": True, "use": "switch"}},
    "switch_at": {"type": "float", "default": 0.3, "min": 0.1, "max": 0.9, "step": 0.05, "ui": "slider", "label": "Switch at",
                  "hint": "Share of the steps before the other text takes over.", "when": {"enabled": True, "use": "switch"}},
    "full_dictionary": {"type": "bool", "default": False, "label": "Ideas dictionary", "ui": "toggleButton",
                        "on_label": "Full dictionary on", "off_label": "Read full dictionary",
                        "hint": "From the next generation until switched off, send all eligible phrases from this Taste key and enabled shortcuts to the worker, including a remote one. Wait for all batches before choosing ideas. Large dictionaries take more time and memory.",
                        "when": {"enabled": True}},
}
