"""Noise schedules, step loops and guidance, written for FunUI.

The maths follows the k-diffusion samplers (Katherine Crowson, MIT) and
ComfyUI's schedulers (GPL-3.0), credited in the README. Each loop offers the
v6 hook points, so features attach to the run instead of patching the model.
"""
