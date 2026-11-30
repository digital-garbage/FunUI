"""Prompt enhancer: a language model rewrites the finished prompt before it is encoded.

Ported from v5. Off by default. On any failure the ORIGINAL prompt goes on and the job's log says why: a rewrite that
did not happen never empties the prompt. The model is a Hugging Face model (owner/name) or a folder on the backend,
read with transformers; it is loaded for the rewrite and freed before the text encoder runs.
"""

CONTRACT = 2
ID = "prompt_enhancer"
TITLE = "Prompt enhancer"
SIDE = "server"
STATION = "prepare"
MOUNT = "generation.prompt"
CATEGORY = "conditioning"
STATUS = "experimental"
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Enhance prompt",
                "hint": "A language model rewrites the prompt before it is encoded. Off, or if it fails, your prompt is used as typed."},
    "model": {"type": "text", "default": "", "label": "Model",
              "hint": "A Hugging Face model (owner/name) or a folder on the backend, such as a Gemma or Qwen chat model. "
                      "A model's own text encoder cannot write prose.", "when": {"enabled": True}},
    "precision": {"type": "enum", "default": "bf16", "label": "Precision",
                  "options": [{"value": v, "label": v} for v in ("bf16", "fp16", "fp32")], "when": {"enabled": True}},
    "style": {"type": "enum", "default": "default", "label": "Style",
              "options": [{"value": "default", "label": "Default"}, {"value": "dynamic", "label": "Dynamic (more motion)"}],
              "hint": "Dynamic asks for an action beat, a change over time and secondary motion in every shot. Typed instructions override it.",
              "when": {"enabled": True}},
    "instructions": {"type": "multiline", "default": "", "label": "Instructions",
                     "hint": "Empty uses the built-in instructions of the Style.", "when": {"enabled": True}},
    "max_length": {"type": "int", "default": 400, "min": 32, "max": 4096, "step": 8, "label": "Max tokens",
                   "hint": "The longest the rewrite may be.", "when": {"enabled": True}},
    "greedy": {"type": "bool", "default": False, "label": "Greedy (always the likeliest word)",
               "hint": "The same rewrite every time; the dials below are not used.", "when": {"enabled": True}},
    "temperature": {"type": "float", "default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05, "label": "temperature",
                    "when": {"enabled": True, "greedy": False}},
    "top_p": {"type": "float", "default": 0.92, "min": 0.0, "max": 1.0, "step": 0.01, "label": "top_p",
              "when": {"enabled": True, "greedy": False}},
    "top_k": {"type": "int", "default": 50, "min": 1, "max": 1000, "label": "top_k", "when": {"enabled": True, "greedy": False}},
    "repetition_penalty": {"type": "float", "default": 1.3, "min": 1.0, "max": 2.0, "step": 0.05, "label": "repetition_penalty",
                           "when": {"enabled": True, "greedy": False}},
    "seed": {"type": "int", "default": 0, "min": 0, "max": 2 ** 31 - 1, "label": "Seed",
             "hint": "0 = a fresh rewrite every run; any other number repeats it.", "when": {"enabled": True}},
    "thinking": {"type": "bool", "default": False, "label": "Thinking",
                 "hint": "Let a thinking model reason first. Its reasoning eats the token budget.", "when": {"enabled": True}},
}
