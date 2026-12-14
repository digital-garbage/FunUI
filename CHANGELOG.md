# Changelog

What is new in each version, in plain words. Newest first.

## [6.0.0] "Dulcet Daffodil" - unreleased

- FunUI runs on its own engine: ComfyUI is no longer needed.
- MiniMax H3 (video with sound) and Stable Diffusion 1.5 run natively, matching ComfyUI's results, and on an RTX PRO 6000 at roughly its speed.
- Quantized model files (int8, nvfp4) run as they are.
- An optional encrypted direct door (`--direct`) moves files faster on rentals that forward a port; it is off unless asked for.
- Settings ▸ Models & Pipeline has one page per kind of module (Sampling, Guidance and so on), and the search finds a single setting by its name and opens its page.
- A module that fails a run is switched off for the next runs and shows "Failed while generating" with a **Turn back on** button.
- Restarting the backend asks: **Restart and keep** (keeps its temporary files), **Restart and clean** (also empties them; your media and kept results stay) or Cancel.
- Models bigger than the computer's memory still run: weights are read from disk as they are needed.
