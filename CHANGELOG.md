# Changelog

What is new in each version, in plain words. Newest first.

## [6.0.0] "Dulcet Daffodil" - unreleased

- FunUI runs on its own engine and needs no other backend.
- MiniMax H3 (video with sound) and Stable Diffusion 1.5 run natively. Compared with ComfyUI, results match and speed is on par on an RTX PRO 6000.
- Quantized model files (int8, nvfp4) run as they are.
- `funui --remote` opens the whole app to other machines, and `funui-backend --remote` the backend alone: over https, with a link that holds the key and the machine's external address.
- An optional encrypted direct door (`--direct`) moves files faster on rentals that forward a port; it is off unless asked for.
- Settings ▸ Models & Pipeline has one page per kind of module (Sampling, Guidance and so on), and the search finds a single setting by its name and opens its page.
- Every module has one on/off switch. Its settings stay readable, greyed out, while it is off, and they are ordered from the main choice to the details.
- The arrow beside **Render** saves only the sound of the timeline, as one audio file.
- Quick A/B compares each clip at the seed it was made with, and can put the earlier clip back. Upscale and Interpolate keep the original as a take.
- The welcome window offers a tour that starts with writing a prompt and making the first video, and frames the part of the screen it talks about.
- **Number shots** goes on counting from a shot tag already written in the prefix or a variable.
- The picker wheel grows with its actions, so every name fits its own slice, and stays inside the window when opened near an edge.
- Menus open at once. What is still being checked or loaded is greyed out and shows a turning mark until it is ready.
- Roll back names the version, branch and commit it goes back to.
- A module that fails a run is switched off for the next runs and shows "Failed while generating" with a **Turn back on** button.
- Restarting the backend asks: **Restart and keep** (keeps its temporary files), **Restart and clean** (also empties them; your media and kept results stay) or Cancel.
- Models bigger than the computer's memory still run: weights are read from disk as they are needed.
