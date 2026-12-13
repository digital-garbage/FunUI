# Changelog

What is new in each version, in plain words. Newest first.

## [6.0.0] "Dulcet Daffodil" - unreleased

- FunUI runs on its own engine: ComfyUI is no longer needed.
- MiniMax H3 (video with sound) and Stable Diffusion 1.5 run natively, matching ComfyUI's results, and on an RTX PRO 6000 at roughly its speed.
- Quantized model files (int8, nvfp4) run as they are.
- An optional encrypted direct door (`--direct`) moves files faster on rentals that forward a port; it is off unless asked for.
- Models bigger than the computer's memory still run: weights are read from disk as they are needed.
