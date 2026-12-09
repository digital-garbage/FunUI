"""AnyFlow 2.0 few-step adapters for MiniMax-H3: 4 steps, no CFG, each step jumps along a curved path.

Ported from NVIDIA's AnyFlow 2.0 (arXiv 2612.05524, github.com/NVlabs/AnyFlow, Apache-2.0), read through the
sfumato-ai/AnyFlow2-H3-safetensors conversion of its two adapters. A file is a rank-256 LoRA for the blocks and the text refiner,
plus a LoRA on a 128-way "curvature" output head: the picture's and the sound's output layers are each split into 128 copies,
and for a step from time t to time r the copies are blended with triangular weights, so the model answers with the average
velocity over the whole jump instead of the velocity at one point. The blend is folded into one layer per step.
"""
from . import server  # noqa: F401
