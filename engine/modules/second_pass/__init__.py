"""Second pass: sample the finished clip again, after sharpening or enlarging it.

Ported from v5. After the first pass, the clip's latent goes through a latent upscaler (an H3 one) and is either brought back to its own size
("sharpen": up, then back down, so the second pass re-denoises the added detail) or kept larger ("upscale": the second pass runs at the new size,
much slower). It is then noised back to where the second schedule starts (a denoise below 1: 0.4 keeps most of the first pass) and sampled
again. A pinned start picture is resized to the new grid so the second pass accepts it. v4's verdict: the H3 second pass works.
"""

CONTRACT = 2
ID = "second_pass"
TITLE = "Second pass"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "proven"
REQUIRES = ["stages"]
SWITCH = "enabled"

_ON = {"enabled": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Second pass",
                "hint": "Samples the finished clip again after sharpening or enlarging it. Costs a whole second sampling."},
    "operation": {"type": "enum", "default": "sharpen", "options": [{"value": "sharpen", "label": "Sharpen"}, {"value": "upscale", "label": "Upscale"}],
                  "label": "Between the passes", "ui": "segmented",
                  "hint": "Sharpen: up, then back to this size; the second pass re-denoises the added detail. Upscale: kept larger; the second pass runs at the new size (much slower).",
                  "when": _ON},
    "upscaler": {"type": "model", "kind": "upscaler", "default": "", "label": "Latent upscaler file",
                 "hint": "MiniMax H3's latent upscaler (latent_upscale_models).", "when": _ON},
    "scale": {"type": "float", "default": 2.0, "min": 1.0, "max": 4.0, "step": 0.05, "label": "Scale", "ui": "slider",
              "hint": "How much the upscaler enlarges the latent.", "when": _ON},
    "denoise": {"type": "float", "default": 0.4, "min": 0.05, "max": 1.0, "step": 0.05, "label": "Second pass denoise", "ui": "slider",
                "hint": "How far back the clip is noised before the second pass. 1 starts over; lower keeps more of the first pass.", "when": _ON},
    "steps": {"type": "int", "default": 6, "min": 1, "max": 100, "label": "Second pass steps",
              "hint": "Steps actually run in the second pass.", "when": _ON},
    "sampler": {"type": "enum", "default": "euler", "options": [{"value": "euler", "label": "euler"}, {"value": "dpmpp_2m", "label": "dpmpp_2m"}],
                "label": "Second pass sampler", "when": _ON},
    "schedule": {"type": "enum", "default": "simple", "options": [{"value": "simple", "label": "simple"}, {"value": "normal", "label": "normal"},
                                                                  {"value": "karras", "label": "karras"}],
                 "label": "Second pass schedule", "when": _ON},
}
