"""First-step seed search: try a few seeds for one step, keep the one your taste likes.

Ported from v5. Before the real run, each candidate seed gets exactly ONE denoising step, its predicted picture is scored by a
judge trained on how your rated clips looked at their first step, and the run continues with the best seed. The first step
already carries most of what a rating reacts to. A win on simple prompts; no help on prompts that depend on word trickery.
Costs one extra model pass per candidate. Candidate steps are marked as probes, so no learning feature records a step the clip
never took. Needs a Taste key with 10+ rated clips, some liked and some disliked.
"""

CONTRACT = 2
ID = "explore_first_step"
TITLE = "First-step seed search"
SIDE = "both"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = ["step_after"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Seed search",
                "hint": "Tries a few seeds for one step each and keeps the one your taste likes. Needs 10+ rated clips, some liked and some disliked."},
    "candidates": {"type": "int", "default": 3, "min": 2, "max": 8, "label": "Seeds to try",
                   "hint": "Each costs one extra step. Your seed is always one of them.", "when": {"enabled": True}},
}
