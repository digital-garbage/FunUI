# How to start generating with FunUI

This is the short path from "installed" to "first clip". It does not explain every setting: the app does that where you use them (hover a control, read its hint).

## 1. Install

Pick one line from the [README](../README.md#installation): the full bundle (app and backend on one machine), the app only (it reaches a backend on another machine over SSH), or the backend only (for a rental or a remote machine). Running the same line again updates FunUI. Check Settings ▸ About FunUI after installing.

## 2. Open FunUI

Start it with `funui`. It opens in your browser at `http://127.0.0.1:8189/fun/` and finds a backend on its own: one already running on this computer, the one installed here, or the last remote one you used. The **Status** button at the top right says which. For a backend on another machine, open **Settings ▸ Backend** and give its ssh address (the whole ssh line from a rental site works) or the link it prints when started with `funui-backend --remote`. The first time you connect over ssh, FunUI shows the machine's fingerprints so you can compare them with what your provider shows. To use an app that runs on another machine, start it there with `funui --remote` and open the link it prints.

## 3. Make a project

**File ▸ Project Setup Wizard** has three steps (Back and Continue sit in its footer): choose your look, name the project, then say yes to the tour if you want a walk through the screen (Help ▸ Start tour runs it again).

These models work today. You choose one in the next step.

| Model | What it makes |
|---|---|
| MiniMax H3 | Video with sound, from text, pictures and clips. On an RTX PRO 6000 its speed is on par with ComfyUI's. |
| Stable Diffusion 1.5 | Text to picture (held as a clip). |
| MiniMax H3-Image | Pictures from text, edited pictures, and pictures made after several references. |

## 4. Pick your files

1. Open **Settings ▸ Ready to generate?** and press **Check this machine**. It checks the backend's machine: ffmpeg, GPU, model folders.
2. Open **Settings ▸ Models & Pipeline**. Open **Model**, choose the model, then a file for each of its parts (denoiser, text encoder, video and audio autoencoders). A part without a file says which folder to put it in. **Steps and sampler** is the next row, and the features follow below. The page marks in red what still needs something.

Put model files in the backend's `~/FunUI/models` (`checkpoints`, `diffusion_models`, `text_encoders`, `vae`, `loras`). Models already in a ComfyUI install on that machine are found and used where they are, never moved or copied.

## 5. Write the story

Click **Composer** (right end of the timeline header) and write all scenes in one box, separated by the cut word (see the Cuts tab). Each piece becomes one scene on the **Scenes** row of the timeline. Composer also keeps `$variables` and shortcuts, and has an optional **Enhance** tab: a language model rewrites each finished prompt. On H3, pick a chat encoder (for example Gemma 4) under Enhance ▸ Engine model ("From the backend's list"), because H3's own encoder cannot write prose.

## 6. Generate

- **▶ Generate** (timeline header) makes every scene on the timeline (not left-out scenes or video clips). An earlier render of a scene stays as a take.
- To make only the picked scenes, right-click **Generate** and choose **Generate selected**. **Takes ×N** makes the same scene several times, differing only by seed.
- **Sampler** (right end of the same header) holds steps, sampler, scheduler, seed and the common switches. While a run goes, the step count shows to its left.
- To give a scene a picture, right-click it in the media bin and open **Use as**.
- No picture needed: on H3, a scene with no source image is generated from text alone.

Watch the Log window if nothing happens: a feature that fails says why there.

## 7. Cut, render, export

**Video 1** holds the finished videos and **Scenes**, right under it, the plan: where each video will land and about how long it will be. Trim, split and move the videos as you like; scenes stay as they are. Drop a video on the line between two others to put it in between, or anywhere else to replace what it covers. A new video starts where its scene starts and replaces what it covers, also another scene's video; nothing else moves. The **＋ Add** menu in the timeline toolbar adds a scene, a video clip or audio track from the bin, an effect or transition, or a text or picture overlay. **Render** (timeline header) joins the timeline into one file, and the ▾ on it saves only the sound. Both stay in the media bin under **Exports**; **⤓ Export** (toolbar) downloads the picked clip with its own sound and keeps a copy there too. A clip whose sound was separated is silent in that file: Render mixes it back in.

## 8. Features marked experimental

**Settings ▸ Models & Pipeline** switches each feature on or off. Many of them are experimental: built and run, but not yet proven over many runs. If one spoils a result, switch it off and compare with the same seed. If a feature fails while generating, that run stops and the Log says why. The feature then stays off for later runs until you press Turn back on beside it in Settings ▸ Models & Pipeline.

## If something goes wrong

- Nothing happens: check the Status button at the top right and the Log window.
- Wrong look: Settings ▸ Appearance. Lost a layout: View ▸ Reset Layout. Lost a project: File ▸ Open recent.
- A bug or a missing feature: please open an [issue](https://github.com/digital-garbage/FunUI/issues).

## Known limits

- **Aspect ratio source** sets the video's shape only; it is not a start frame. Use **First frame** for that.
- For first steps on a smaller picture and the rest at full size, use **Two stages** in Settings ▸ Models & Pipeline. It works on H3 and is experimental.
