# How to start generating with FunUI

This is the short path from "installed" to "first clip". It does not explain every station or setting: the app does that where you use them (hover a control, read its hint).

## 1. Install

Pick one line from the [README](../README.md#installation): the full bundle (app and backend on one machine), the app only (it reaches a backend on another machine over SSH), or the backend only (for a rental or a remote machine). Running the same line again updates FunUI. Check Settings ▸ About FunUI after installing.

## 2. Open FunUI

Start it with `funui`. It opens in your browser at `http://127.0.0.1:8189/fun/` and finds a backend on its own: one already running on this computer, the one installed here, or the last remote one you used. The chip at the top right says which. For a backend on another machine, open **Settings ▸ Backend** and give its ssh address (the whole ssh line from a rental site works) or the link it printed. The first time, FunUI shows the machine's fingerprints so you can compare them with what your provider shows.

## 3. Make a project

**File ▸ Project Setup Wizard** has three steps (Back and Continue sit in its footer): choose your look, name the project, then say yes to the tour if you want a walk through the screen (Help ▸ Start tour runs it again).

| Model | State |
|---|---|
| MiniMax H3 | Text to video with sound. Matches ComfyUI's results, at roughly the same speed on an RTX PRO 6000. |
| Stable Diffusion 1.5 | Text to picture (held as a clip). |
| MiniMax H3-Image | Text to picture. |
| LTX 2.3 and 2.5 | Coming back as they are ported to FunUI's backend. |

## 4. Pick your files

1. Open **Settings ▸ Ready to generate?**. It checks the backend's machine: ffmpeg, GPU, model folders.
2. Open **Settings ▸ Models & Pipeline**. Each model is a few fixed stations: model, prompt, size, sampling. Choose a file in each card marked with an orange dot (denoiser, text encoder, video and audio autoencoders); a card with no file yet says which folder to put it in. The page says how many stations still need something.

Put model files in the backend's `~/FunUI/models` (`checkpoints`, `diffusion_models`, `text_encoders`, `vae`, `loras`). Models already in a ComfyUI install on that machine are found and used where they are, never moved or copied.

## 5. Write the story

Click **Composer** (right end of the timeline header) and write all scenes in one box, separated by the cut word (see the Cuts tab). Each piece becomes one clip on the timeline. Composer also keeps `$variables`, templates and shortcuts, and has an optional **Enhance** tab: a language model rewrites each finished prompt. On H3, pick a chat encoder (for example Gemma 4) under Enhance ▸ Engine model ("From the backend's list"), because H3's own encoder cannot write prose.

## 6. Generate

- **▶ Generate** (timeline header) makes every scene on the timeline (not left-out scenes or video clips). An earlier render of a scene stays as a take.
- **Selected** makes only the picked scene. **Takes ×N…** makes the same scene several times, differing only by seed.
- **⏱ Sampler** (right end of the same header) holds steps, sampler, scheduler, seed and the common switches. While a run goes, the step count shows to its left.
- No picture needed: on H3, a scene with no source image is generated from text alone.

Watch the Log window if nothing happens: a feature that fails says why there.

## 7. Cut, render, export

Trim and split clips on the timeline. The **＋ Add** menu in the timeline toolbar adds a scene, a video clip or audio track from the bin, an effect or transition, or a text or picture overlay. **Render** (timeline header) joins the timeline into one file; **⤓ Export** (toolbar) downloads the picked clip (picture only: a clip whose sound was separated is silent there, Render mixes it).

## 8. Teach it your taste (optional)

Rate a result with **Rate scene...** in the timeline header, next to **Takes ×N...** (liked, disliked, bad image, bad composition). **Upscale** and **Interpolate** appear beside it once you set them to "When I press" in their settings. Set a **Taste key** (the ⚠ chip on the timeline points to it: **Settings ▸ Models & Pipeline**, under System ▸ Taste key; **Settings ▸ Refinement & Taste** lists and deletes keys), a name for what the ratings teach, such as a style or a character. Without a key nothing is remembered. **Settings ▸ Refinement & Taste** lists, exports and deletes keys.

**What learns from ratings.** Only features that say so in their hint: for example Taste steering (REINS), Attention explorer, Decisiveness, Taste prompt nudge, Velocity bias, EchoShift and First-step seed search. Each run keeps a compact numeric summary of how the model behaved (no pictures or text). When you rate that run, the summary is filed under your key as liked or disliked. A learning feature then pushes new runs toward the liked summaries and away from the disliked ones. Newer ratings count more than old ones, so your taste can move. Everything stays on your computer.

**How much you need.** It differs per feature and the hint says so. Most need at least 2 liked and 2 disliked runs under the same key. Taste prompt nudge and similar prompt-based ones need 3 liked clips. First-step seed search needs 10 rated clips with both kinds. Until there is enough, the feature does nothing and the Log tells you it needs more ratings. LoRA training works differently: choose Liked results as the data and it trains a LoRA on your liked clips.

## 9. Features marked experimental

**Settings ▸ Models & Pipeline** switches each feature on or off. Several features are experimental: built and run, but not yet proven over many runs. If a feature fails while generating, that run stops and the Log says why. The feature then stays off for later runs until you press Turn back on beside it in Settings ▸ Models & Pipeline.

## If something goes wrong

- Nothing happens: check the Status button at the top right and the Log window.
- Wrong look: Settings ▸ Appearance. Lost a layout: View ▸ Reset Layout. Lost a project: File ▸ Open recent.
- A bug or a missing feature: please open an [issue](https://github.com/digital-garbage/FunUI/issues).

## Known limits

- The Start picture slot sets the video's shape only; it is not a start frame. Use First frame for that.
- For first steps on a smaller picture and the rest at full size, use **Two stages** in Settings ▸ Models & Pipeline. It works on H3 and is marked experimental. "Finish at full size by: Steppe upscaler" draws the whole clip at half the size and lets a small Steppe network (a file from TensorForger/Steppe-H3-Video in `latent_upscale_models`) make it twice as big, and optionally twice the frame rate (48 a second), with no second sampling.
