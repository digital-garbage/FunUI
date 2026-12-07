"""H3 corrector: a small trained network that fixes H3's picture prediction at every step.

Ported from v5. At each step it reads the noisy picture, H3's prediction and the prompt's text states, and predicts what
is still wrong; that correction is capped at a share of the prediction's size and added to the picture part of the
prediction (the sound is left alone). Optional: any H3 model runs without it. The corrector file must come from the same
family as the model (Sulphur AI's s3_corrector works with Sulphur 3 and other H3 models). Costs one extra network pass
per step (about 2B weights).
"""

CONTRACT = 2
ID = "corrector"
TITLE = "H3 corrector"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "guidance"
STATUS = "experimental"
REQUIRES = ["audio_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Correct each step",
                "hint": "A small trained network adds a fix to the picture at every step. Needs a corrector file; costs one extra pass per step."},
    "file": {"type": "model", "kind": "corrector", "default": "", "label": "Corrector file",
             "hint": "A corrector from the h3_correctors folder.", "when": {"enabled": True}},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "label": "Strength", "ui": "slider",
                 "hint": "1 = as trained. Lower fades the fix out, higher exaggerates it.", "when": {"enabled": True}},
    "fast": {"type": "bool", "default": True, "label": "Fast int8 path",
             "hint": "Runs the corrector's big layers the way the model's are run: rotated int8 weights and the fused int8 kernels. Quicker and uses a quarter of the memory; its weights are rounded to 8 bits. Applies when the file is loaded.", "when": {"enabled": True}},
    "budget": {"type": "float", "default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05, "label": "Largest fix", "ui": "slider",
               "hint": "The fix is softly capped at this share of the prediction's own size, before Strength is applied. Sulphur was trained at 0.5.", "when": {"enabled": True}},
}
