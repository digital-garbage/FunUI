"""Turbo sampler: a step rule made for few-step turbo runs, aware of Two stages, for any step count.

Ported from v5. Replaces the chosen sampler for the run (one model call per step, no extra cost) with a flow step that has these dials:
fresh noise per step (the next point is `(1 - s) * picture + s * noise`; the noise is the model's own implied noise blended with
fresh noise by `eta`, 0 = plain Euler, 1 = a full re-draw as in consistency sampling; `eta` runs from "Noise at the start" to
"Noise at the end" across the WHOLE schedule, so it means the same for 3+2 steps, 4+4 or a run without Two stages), second order late
in the run (faded in with progress; history starts fresh in each stage), and a polish step (after the last step, noise the finished
picture back to a small sigma and let the model answer once more at full size; one extra model call, last stage only).
The sound is stepped without fresh noise and without second order.

Ideas and credit: consistency models (Song et al., arXiv 2303.01469) and latent consistency models (Luo et al., arXiv 2310.04378)
for the re-noise-and-answer multistep rule; k-diffusion (Katherine Crowson) for ancestral-style noise injection; NVIDIA Sol-H3
(arXiv 2609.35110) for the cross-resolution schedule this is tuned around.
"""

CONTRACT = 2
ID = "turbo_sampler"
TITLE = "Turbo sampler"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = []
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Turbo sampler",
                "hint": "Replaces the sampler with a step rule made for few-step turbo runs. No extra model calls; works with any step count and Two stages."},
    "keep_sampler": {"type": "bool", "default": False, "label": "Keep the chosen sampler",
                     "hint": "The chosen sampler keeps the steps; Turbo adds fresh noise and a polish step on top.", "when": {"enabled": True}},
    "noise_start": {"type": "float", "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Noise at the start", "ui": "slider",
                    "hint": "How much of each early step's noise is drawn fresh. 0 = plain Euler, 1 = a full re-draw.", "when": {"enabled": True}},
    "noise_end": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Noise at the end", "ui": "slider",
                  "hint": "The same for the last steps; it fades from the start value to this one across the whole run.", "when": {"enabled": True}},
    "second_order": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Second order late", "ui": "slider",
                     "hint": "How much the late steps lean on the step before. 0 = off. It fades in over the run. Strong values can distort the picture.",
                     "when": {"enabled": True, "keep_sampler": False}},
    "polish": {"type": "float", "default": 0.25, "min": 0.0, "max": 0.6, "step": 0.01, "label": "Polish step sigma", "ui": "slider",
               "hint": "0: off. Otherwise adds one extra polish pass at the size the last stage draws, from this noise level. The sound is redrawn too, more with higher values.",
               "when": {"enabled": True}},
}
