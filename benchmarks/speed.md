# Speed baseline: 640x704, 362 frames

A reference run for comparing speed changes under the same conditions. Report seconds per stage and the change against these numbers.

**Conditions**
- Card: NVIDIA RTX PRO 6000 Blackwell (rented)
- Size: 640x704, 362 frames, 8 steps
- Two stages: 5 steps at 70% of the size, then 3 at the full size, enlarged by bicubic
- Model file: int8
- Attention: SLA with the sol-attn method on comfy_kitchen (comfy-kitchen 0.2.42), tau 1.30, about 85% of key blocks skipped
- Attention bandit on, no model compile

**Result (job 8d92c9dc, 2026-12-02)**
- Sampling: 36 s for the 8 steps
- Stage 1: 3.2 to 3.3 s per step
- Stage 2: 8.9, 7.2 and 7.2 s per step
- First model call: 6.2 s (warm-up)
- Attention took 1.3 s of 5.3 s per model call on average (24%); the rest is the matrix products and small steps

**Other measurement at this size**
- With Veda attention instead of sol-attn the whole job took about 2 minutes (no per-step log).

**Second reference: 768x864, 362 frames (job de73a54e, same setup)**
- Stage 1: about 5.1 s per step, about 25 s of steady steps for the 5 steps (the first call needs about 8 s more for warm-up)
- Regular ComfyUI with the same size and frames: stage 1 in under 30 s
