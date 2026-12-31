"""SLA: block-sparse attention for MiniMax H3, the speed-up the SLA turbo LoRA was distilled for.

Ported from v5 (itself from ComfyUI-H3-SLA-Attention, MIT, whose kernel and block map come from
LightX2V, Apache-2.0). Mean-pool Q and a smoothed K into blocks, score them with one small matmul,
and attend only the top share of key blocks per query block. Nothing is trained or loaded.

Two engines: FunUI's Triton kernel, and the compiled sol_attn kernel of the comfy-kitchen package where that package is
installed (the only engine for the sol-attn method). Veda (a learned predictor and its own Triton kernel) is a third method. VSA (cube tiling and the model's own coarse branch) is the fourth; it needs H3 weights trained for it.
Sol-Attn2 (folder sol_attn2) is the fifth: NVIDIA's kernels that skip like sol-attn and do the arithmetic in 4 bits.
"""

CONTRACT = 2
ID = "sla"
TITLE = "SLA attention"
SIDE = "server"
STATION = "sample"
MOUNT = "station.sla"
CATEGORY = "model"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = ["attention", "step_before"]
# SLA's attention hook answers by itself when it runs a sparse kernel, so it must be the innermost one: everything that changes
# what attention sees (the queries, keys or bias) runs first and SLA computes on the result. A hook after it would never be called.
AFTER = ["attention_steering", "ideas", "attention_bandit", "attention_temperature", "block_map", "phrase_probe", "prompt_markup", "q_steer"]
SWITCH = "enabled"

_ON = {"enabled": True}

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Use SLA",
                "hint": "Speeds up MiniMax H3 with a quality trade-off, and is what the SLA turbo LoRA needs. Needs an NVIDIA card."},
    "method": {"type": "enum", "default": "sla", "label": "Method", "when": _ON,
               "options": [{"value": "sla", "label": "sla: a fixed share"},
                           {"value": "sol-attn", "label": "sol-attn: adapts per block"},
                           {"value": "sol-attn2", "label": "sol-attn2: 4-bit, RTX PRO 6000 or 5090"},
                           {"value": "veda", "label": "veda: learned, needs a predictor file"},
                           {"value": "vsa", "label": "vsa: needs a model trained for it"}],
               "hint": "How the parts to skip are chosen. sol-attn2 skips like sol-attn and computes the rest in 4 bits: made to be faster, but compare the picture. On other cards sol-attn runs instead."},
    # what belongs to the picked method
    "sparsity": {"type": "float", "default": 0.90, "min": 0.0, "max": 0.99, "step": 0.01, "label": "Sparsity",
                 "when": {"enabled": True, "method": ["sla", "vsa"]},
                 "hint": "How much of the attention is skipped. Higher is faster but softer. 0.90 is a good start; below 0.60 it is slower than normal attention."},
    "sparsity_start": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "label": "Sparsity at the start",
                       "when": {"enabled": True, "method": "sla"},
                       "hint": "Skips less at the first steps and more at the last, up to the sparsity above. 0 turns it off. Try 0.70 with sparsity 0.90."},
    "engine": {"type": "enum", "default": "comfy_kitchen", "label": "Engine", "when": {"enabled": True, "method": "sla"},
               "options": [{"value": "comfy_kitchen", "label": "Compiled kernel"}, {"value": "triton", "label": "Triton"}],
               "hint": "What runs the faster attention. Compiled kernel needs the kernel package installed on the backend (the Ready to generate check says if it is missing); "
                       "Triton is FunUI's own, with more options. The other one runs when the picked one is missing."},
    "block_size": {"type": "enum", "default": 64, "label": "Block size", "when": {"enabled": True, "method": "sla", "engine": "triton"},
                   "options": [{"value": 64, "label": "64"}, {"value": 128, "label": "128"}],
                   "hint": "Smaller blocks follow the audio more closely at about the same speed. Use 128 only if sound does not matter."},
    "stabilize_motion": {"type": "bool", "default": False, "label": "Stabilize motion", "when": {"enabled": True, "method": "sla", "engine": "triton"},
                         "hint": "Triton engine: removes a faint double image on fast motion. Uses a little more memory."},
    "tail": {"type": "bool", "default": False, "label": "Keep a summary of skipped parts", "when": {"enabled": True, "method": "sla", "engine": "comfy_kitchen"},
             "hint": "Compiled kernel engine: also keeps a rough summary of the skipped parts. Leave it off to match the SLA turbo LoRA."},
    "tau": {"type": "float", "default": 1.3, "min": 0.0, "max": 4.0, "step": 0.05, "label": "Tau",
            "when": {"enabled": True, "method": ["sol-attn", "sol-attn2"]},
            "hint": "Higher skips more attention. About 1.0 is gentle, 2.0 is aggressive."},
    "veda_predictor": {"type": "model", "kind": "veda_predictor", "default": "", "optional": True, "label": "Veda predictor", "when": {"enabled": True, "method": "veda"},
                       "hint": "The predictor file for Veda. Blank takes the text-to-video one when it is there, else the first. It runs at the budget it was trained for, so the sparsity settings do not apply."},
    "references": {"type": "enum", "default": "off", "label": "Reference pictures", "when": {"enabled": True, "method": ["sla", "sol-attn", "sol-attn2"]},
                   "options": [{"value": "off", "label": "off"}, {"value": "light", "label": "light"}, {"value": "heavy", "label": "heavy"}],
                   "hint": "off: skipped like the video. light: keeps the most relevant parts. heavy: kept exact, but slow with big references."},
    # every method
    "protect_audio": {"type": "bool", "default": True, "label": "Keep prompt and sound exact", "when": _ON,
                      "hint": "Keeps the prompt and the sound at full attention, so the soundtrack does not degrade while the picture still looks fine."},
    "dense_steps": {"type": "text", "default": "1", "label": "Full-attention steps", "when": _ON,
                    "hint": "Steps that use normal attention, counted from 1 ('1', '1-2', '1,6'). The first step sets the layout, so it is exact by default. Blank or 0 means none."},
    "dense_last_steps": {"type": "int", "default": 0, "min": 0, "max": 200, "label": "Full attention on the last steps", "when": _ON,
                         "hint": "Runs the last N steps with normal attention for a cleaner finish. Costs extra time; 0 is fine for most runs."},
    "min_seq_len": {"type": "int", "default": 8192, "min": 0, "max": 10_000_000, "label": "Shortest input sped up", "when": _ON,
                    "hint": "Short inputs below this length skip the speed-up, because it would not pay off there. Leave at the default."},
}
