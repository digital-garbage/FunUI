"""Streaming generation: the clip is made chunk by chunk and the video grows while the run goes on.

Each chunk is 5 latent frames (17 video frames). It is sampled with the last few finished chunks, and their sound, laid in front of it as
condition blocks, so the clip continues instead of restarting. After each chunk (or every few) the longer video is sent to the app,
which swaps it in for the shorter one: Watch live, beside the progress bar, plays it. Stop keeps what is finished.
Experimental: the model was never trained to continue a clip this way, so how well the chunks join is untested. The finishing modules (look, watermark,
cutting the opening) work on each chunk as it is made, so the finished clip is never encoded a second time; interpolation does not apply.
"""

CONTRACT = 2
ID = "streaming"
TITLE = "Streaming"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["audio_stream"]
SWITCH = "enabled"
BEFORE = ["sla"]                  # Mix Forcing's attention rules sit outside the sparse attention, so they always apply

CLASHES = [
    {"with": "two_stage", "with_when": {"finish_by": "steppe"},
     "say": "Streaming does not work with the Steppe upscaler of Two stages. Switch one of them off, or pick another way to finish at full size."},
    {"with": "two_stage", "when": {"mode": "plain", "motion_continuity": True}, "with_when": {"finish_by": "c2s"},
     "say": "Streaming's Continue motion between chunks does not work with Two stages' Growing picture. Switch one of them off."},
    {"with": "few_step", "when": {"mode": "spark"},
     "say": "Few-step and Streaming's SparkStreamer mode each bring their own weights and steps. Switch one of them off, or pick another Streaming mode."},
]

_ON = {"enabled": True}
_PLAIN = {"enabled": True, "mode": "plain"}
_CLASSIC = {**_PLAIN, "motion_continuity": False, "relax": False}
_MOTION = {**_PLAIN, "motion_continuity": True}
_WHOLE = {**_MOTION, "relax": False}      # whole past chunks in view, which Relax Forcing replaces
_SPARK = {"enabled": True, "mode": "spark"}
_MIX = {"enabled": True, "mode": "mix"}
_NOT_SPARK = {"enabled": True, "mode": ["plain", "mix"]}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Streaming",
                "hint": "Generates the video in order, one chunk after another, each continuing the last. The video so far plays in the app while the rest is still being made. A chunk is 17 frames by default."},
    "mode": {"type": "enum", "default": "plain", "ui": "segmented", "label": "Mode", "options": [
        {"value": "plain", "label": "Plain"}, {"value": "spark", "label": "SparkStreamer"}, {"value": "mix", "label": "Mix Forcing"}],
             "hint": "Plain: the model as it is, the finished chunks laid in front of the new one. SparkStreamer: Alibaba's adapter file, "
                     "4 steps a chunk. Mix Forcing: for the Mix Forcing LoRA (load it in the LoRA list), its own rules.", "when": _ON},
    # Plain
    "motion_continuity": {"type": "bool", "default": True, "label": "Continue motion between chunks",
                          "hint": "Each chunk starts from the last frames (up to 17) of the one before, so the motion goes on. Off: it only sees the finished "
                                  "chunks. With the project's motion continuity, the first chunk goes on from the scene before.", "when": _PLAIN},
    "relax": {"type": "bool", "default": False, "label": "Relax Forcing",
              "hint": "Experimental. A new chunk sees the clip's first frames, one telling frame from the middle and the latest frames, "
                      "instead of whole past chunks. Made to keep the art style without the video standing still. Costs little.", "when": _PLAIN},
    "older_history": {"type": "bool", "default": False, "label": "Keep older chunk history",
                      "hint": "Off: a new chunk sees only the last frames of the one before it. On: it also sees whole earlier chunks as references, "
                              "so the look drifts less, but each chunk costs more.", "when": _WHOLE},
    "older_count": {"type": "int", "default": 1, "min": 1, "max": 5, "label": "Older chunks in view", "ui": "slider",
                    "hint": "How many chunks before the last one stay in view. More keeps the look steadier but each chunk costs more.", "when": {**_WHOLE, "older_history": True}},
    "history": {"type": "int", "default": 2, "min": 1, "max": 5, "label": "Past chunks in view", "ui": "slider",
                "hint": "How many finished chunks each new chunk sees. More keeps motion and look together but each chunk costs more.", "when": _CLASSIC},
    "tail": {"type": "int", "default": 0, "min": 0, "max": 128, "max_from": "chunk", "max_from_default": 5, "ui": "slider",
             "label": "Latent frames of the last chunk in view",
             "hint": "0 shows the whole chunk. Fewer: the next chunk sees only this many latent frames from the end of the last one (4 video "
                     "frames each), so it cannot fall back to that chunk's start, and each chunk costs less memory. Below the whole chunk, "
                     "only the last chunk is in view.", "when": _CLASSIC},
    "past_first": {"type": "bool", "default": False, "label": "Start picture of past chunks in view",
                   "hint": "Each past chunk's own first latent frame (a single start picture) is left out of what the new chunk sees, so the new chunk "
                           "cannot fall back to it. The rest of the past chunk stays, in its place.", "when": _CLASSIC},
    "anchor": {"type": "bool", "default": True, "label": "Keep the first frame in view",
               "hint": "Once the first chunk is out of view, its first frame stays as a reference, so the look does not drift.", "when": _CLASSIC},
    "cache": {"type": "enum", "default": "off", "options": [{"value": "on", "label": "On"}, {"value": "off", "label": "Off"}], "label": "History cache",
              "hint": "Reads each finished chunk once and keeps its keys and values, so every step only works on the new chunk: much faster. Finished "
                      "chunks do not see the new one. Off sends the finished chunks as condition rows every step.", "when": _CLASSIC},
    "refs_each": {"type": "bool", "default": True, "label": "Reference in every chunk",
                  "hint": "The reference pictures and clips are laid in front of every chunk, not only the first, so the look cannot drift away from them. The video may cling to them too much, such as restarting from the picture in each chunk.",
                  "when": _PLAIN},
    "sound": {"type": "enum", "default": "tail", "label": "Sound the new chunk hears", "ui": "segmented", "options": [
        {"value": "tail", "label": "Sound tail"}, {"value": "all", "label": "All past chunks"}, {"value": "none", "label": "None"}],
              "hint": "With the whole sound of the past chunks in view the model tends to play it again. The last half second lets it carry on from "
                      "where the sound ends. With motion continuity the tail spans the overlap, and All past chunks needs Keep older chunk history. None leaves sound unconditioned.", "when": _PLAIN},
    "continue_wording": {"type": "bool", "default": False, "label": "Continue wording",
                         "hint": "Adds words of its own to the prompt: every chunk after the first reads it with a short lead-in saying the video continues "
                                 "without a cut. Off, the model reads only your prompt (prefixes, global prompt and postfixes). Without the lead-in each chunk "
                                 "may play the whole prompt from its start again.", "when": _PLAIN},
    # SparkStreamer
    "adapter": {"type": "model", "kind": "spark_adapter", "default": "", "label": "SparkStreamer adapter file",
                "hint": "Alibaba's SparkStreamer-H3 adapter (adapter.pt, in the loras or spark folder). 4 steps a chunk, the last 5 chunks in view, "
                        "history cache on (off with a camera move).", "when": _SPARK},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05, "label": "Adapter strength", "ui": "slider",
                 "hint": "How strongly the adapter's LoRA is added.", "when": _SPARK},
    "camera": {"type": "enum", "options": [{"value": v, "label": v.capitalize()} for v in ("static", "pan", "dolly", "orbit")], "default": "static",
               "label": "Camera move", "hint": "Experimental. The adapter was trained with camera poses; this gives it a simple move to follow.", "when": _SPARK},
    "camera_amount": {"type": "float", "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.1, "label": "Camera move amount",
                      "hint": "Pan and orbit: turn 20 degrees a second for each unit. Dolly: units a second along the view.", "when": _SPARK},
    # Mix Forcing
    "mix_history": {"type": "int", "default": 12, "min": 1, "max": 12, "label": "Past chunks kept", "ui": "slider",
                    "hint": "The LoRA was trained with up to 12. Fewer use less memory. Each chunk sees one prompt (use Timed prompts) and the "
                            "reference picture.", "when": _MIX},
    # every mode
    "chunk": {"type": "int", "default": 5, "min": 2, "max": 128, "label": "Chunk length (latent frames)", "ui": "slider", "estimate": "latent_seconds",
              "hint": "Latent frames in each chunk: 5 is 17 video frames (about 0.7 s), 10 is 34, 20 is 68, 37 is 124 (a block of 5 latent frames is 17 frames, so multiples of 5 fit the model best). Longer chunks keep motion steadier inside "
                      "each chunk and show seams less often, but each one costs more and the video grows in bigger steps. SparkStreamer and Mix "
                      "Forcing were trained with 5, so other lengths there are an experiment.", "when": _ON},
    "steps": {"type": "int", "default": 8, "min": 0, "max": 60, "label": "Steps per chunk", "ui": "slider",
              "hint": "Every chunk runs this many steps of the run's own sampler, so a clip costs chunks times that. 0 keeps the sampler's count. Not used with Few-step or the first and full size steps of Two stages, which bring their own.",
              "when": _NOT_SPARK},
    "seam": {"type": "enum", "default": "alone", "label": "Picture decoding", "ui": "segmented", "options": [
        {"value": "alone", "label": "Each chunk alone"}, {"value": "joint", "label": "With the chunk before"}],
             "hint": "Alone decodes each chunk to pictures the way the model made it, a fresh start every time. With the chunk before decodes the two "
                     "together: smoother at the seam, but the new chunk's first latent frame was made as a single start picture and is read as four. Motion overlap always decodes the held frames with the new ones.",
             "when": _ON},
    "timed": {"type": "multiline", "default": "", "label": "Timed prompts",
              "hint": "One line per change, from that time on: '30: the new prompt' (seconds) or '1:30: the new prompt'. Before the first line the job's "
                      "own prompt is used. Each line gets the scene's prefix, shortcuts and postfix. You can also write them in a scene's "
                      "text (or the global prompt) with a '&' in front, such as '&30: the new prompt': that scene then uses them too. The prompt changes at the chunk start nearest to each time. The prompt enhancer and Movement infusion do not change these lines.", "when": _ON},
    "every": {"type": "int", "default": 1, "min": 1, "max": 20, "label": "Show it every N chunks", "ui": "slider",
              "hint": "How often the longer video is sent to the app while it grows. 1 is after every chunk.", "when": _ON},
}
