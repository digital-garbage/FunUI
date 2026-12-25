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
REQUIRES = ["video_stream", "audio_stream", "flow_shift"]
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
    "only_tensor": {"type": "bool", "default": False, "label": "Only ideas tensor",
                    "hint": "Leaves your prompt out: the video model reads only a prompt made of the ideas. References and pictures stay. "
                            "Your prompt still decides which ideas are picked. If none is found, your prompt is used.", "when": {"enabled": True}},
    "full_dictionary": {"type": "bool", "default": False, "label": "Ideas dictionary", "ui": "toggleButton",
                        "on_label": "Full dictionary on", "off_label": "Read full dictionary",
                        "hint": "From the next generation until switched off, send all eligible phrases from this Taste key and enabled shortcuts to the worker, including a remote one. Wait for all batches before choosing ideas. Large dictionaries take more time and memory.",
                        "when": {"enabled": True}},
}
