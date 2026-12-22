# Changelog

What is new in each version, in plain words. Newest first.

## [6.0.0] "Dulcet Daffodil" - unreleased

- FunUI runs on its own engine and needs no other backend.
- MiniMax H3 (video with sound), MiniMax H3-Image and Stable Diffusion 1.5 run natively. Compared with ComfyUI, results match and speed is on par on an RTX PRO 6000.
- Quantized model files (int8, nvfp4, and w3a8 to w6a8, which take 3 to 6 bits a value) run as they are. The packed ones are unpacked to int8 once where the card has the room, and at every step where it has not.
- `funui --remote` opens the whole app to other machines, and `funui-backend --remote` the backend alone: over https, with a link that holds the key and the machine's external address.
- An optional encrypted direct door (`--direct`) moves files faster on rentals that forward a port; it is off unless asked for.
- Settings ▸ Models & Pipeline has one page per kind of module (Sampling, Guidance and so on), and the search finds a single setting by its name and opens its page.
- Every module has one on/off switch. Its settings stay readable, greyed out, while it is off, and they are ordered from the main choice to the details.
- The triangle on **Render** offers to save only the sound of the timeline, as one audio file.
- The page no longer reloads when a backend is connected for the first time, or when another one is connected.
- The media bin has an **Exports** tab: finished renders, sounds and clips saved from the timeline stay there until you delete them.
- A right-click on a file in the media bin has one **Use as** menu: reference, first frame, last frame or aspect ratio source, for the selected scene or for all scenes, new ones included. A second click takes it back.
- Select mode in the media bin has **Select all** and **Deselect all**, and picks files by pulling a rectangle over them.
- The media bin has a search and tags: files are found by name, format or tag, and can be narrowed to the ones that have all the chosen tags.
- Quick A/B compares each clip at the seed it was made with, and can put the earlier clip back. Upscale and Interpolate keep the original as a take.
- The welcome window offers a tour that starts with writing a prompt and making the first video, and frames the part of the screen it talks about.
- **Number shots** goes on counting from a shot tag already written in the prefix or a variable.
- The picker wheel shows one icon per action and names the one you point at in its middle. It keeps one compact size and stays inside the window when opened near an edge.
- Composer ▸ Enhance and the Project tab follow the layout of Settings: folding groups with bold title bars that show their main choice while closed, and rows with the name on the left and the control on the right.
- Menus open at once. What is still being checked or loaded is greyed out and shows a turning mark until it is ready.
- Models & Pipeline has two small buttons above every page: Refresh, and Undo, which takes back one change at a time and names it first.
- The LoRA page shows eight groups that open and close, one per LoRA, each with its file, strengths and stage.
- The Taste key is back in Settings ▸ Models & Pipeline ▸ System. With a key typed, Attention steering and Shot memory learn under that name; without one they learn for each model file. **Freeze learning** stops both.
- Attention steering adds ideas to a video: a few things, actions and camera moves that H3's own text reader links with your prompt. Liking a clip brings its ideas and similar ones back more often, disliking it makes them rarer, and some draws try something new. Streamed videos get them in every chunk. The prompt itself is not changed, and the log names what was added and how strongly it is linked.
- Codec pruning needs no extra download any more and runs on every system: FunUI has its own code for it. A reference it cannot read is used whole.
- A paused LoRA training can be carried on after the backend restarted. A training that is going on counts as work: stopping, restarting or cleaning the backend asks first, and pauses it with its state kept.
- When the backend dies in the middle of a streamed video, the chunks that already arrived are kept as a video.
- Plain streaming goes on with the motion of the chunk before by default. The switch **Continue motion between chunks** brings the earlier way back.
- An update clears the results on the backend that are already on this computer. Pictures and clips sent to it, and results that never arrived here, stay.
- The media bin says that files are being sent only when the backend does not have them, and says when it is still asking.
- Streaming works with AV1 as the video codec too: its chunks are joined on this computer like those of H.264 and H.265.
- A LoRA made for the full MiniMax H3 is placed on the right blocks of an H3-Tiny file that was made without some of them.
- When a server's SSH key has changed, FunUI says so and lets you accept the new one instead of only refusing.
- A video is saved as H.264 when the backend's ffmpeg cannot write the chosen H.265 or AV1. **Check this machine** in Settings ▸ Ready to generate? names it before a run.
- Shot memory works together with Two stages: the liked layout is placed on the smaller picture the run starts from.
- A scene starts from the last frame of the clip before it even when it was added a moment before **Generate**.
- The preview plays without dropping frames in its first seconds: the video is read ahead, and the timeline costs the browser far less while it plays.
- Playing a clip costs the computer far less: H.264 takes are played from the file as it was made, where each clip, and each trim of it, was encoded again first. H.265 and AV1 takes are converted once, on half of the processor.
- Two parts of one split clip play on without a stop between them.
- Crop edges, Fill frame, zoom and blur look in the monitor as they do in the finished video, whatever the shape of the monitor.
- Splitting a clip keeps its length when the project's clip length was changed after it was made.
- The file lists in the module settings fill in when a backend connects after the page was opened.
- The takes of a scene fold to one line that keeps the Earlier and Later buttons. Every take can be reached, and generating again with the same seed and settings shows the take it already made instead of listing it twice.
- The variables in the Composer stand in one list, a line for each.
- The prompt enhancer sends each shortcut and lorebook entry once, also when it is picked in two places, and keeps a rating next to the rewrite it is about. The shortcuts it shows the model can be edited in Composer ▸ Enhance ▸ Reference.
- What you write or pick for the enhancer and the Helper is sent whole: long notes, answers, variables and conversations are no longer shortened. Shortcuts picked by name are always sent, and a lorebook gives the entries the prompt mentions.
- Every instruction the app sends to the language model can be read and changed in Composer ▸ Enhance ▸ System prompts, the Helper's too.
- The enhancer sees every picture of a scene, and a video or sound among the references no longer stops the rewrite.
- The Helper is told your Notes and its tools once, and no longer gets copies of the enhancer's conversation.
- The names of the timeline's tracks stay in view however far you scroll, and Render is easier to read in the light theme.
- Roll back names the version, branch and commit it goes back to.
- A module that fails a run is switched off for the next runs and shows "Failed while generating" with a **Turn back on** button.
- Restarting the backend asks: **Restart and keep** (keeps its temporary files), **Restart and clean** (also empties them; your media and kept results stay) or Cancel.
- Models bigger than the computer's memory still run: weights are read from disk as they are needed.
