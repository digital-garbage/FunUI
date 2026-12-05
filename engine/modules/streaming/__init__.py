"""Streaming generation: the clip is made chunk by chunk and the video grows while the run goes on.

Each chunk is 5 latent frames (17 video frames). It is sampled with the last few finished chunks, and their sound, laid in front of it as
condition blocks, so the clip continues instead of restarting. After each chunk (or every few) the longer video is sent to the app,
which swaps it in for the shorter one: Watch live, beside the progress bar, plays it. Stop keeps what is finished.
Experimental: the model was never trained to continue a clip this way, so how well the chunks join is untested. Modules that finish a
whole clip (post-processing, interpolation) do not apply to a streamed run.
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

_ON = {"enabled": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Streaming",
                "hint": "Makes the clip chunk by chunk and shows the video while it grows. The length is made in chunks of 17 frames."},
    "history": {"type": "int", "default": 2, "min": 1, "max": 5, "label": "Past chunks in view", "ui": "slider",
                "hint": "How many finished chunks each new chunk sees. More keeps motion and look together but each chunk costs more.", "when": _ON},
    "cache": {"type": "enum", "default": "auto", "options": [{"value": "auto", "label": "Auto"}, {"value": "on", "label": "On"}, {"value": "off", "label": "Off"}], "label": "History cache",
              "hint": "Reads each finished chunk once and keeps its keys and values, so every step only works on the new chunk: much faster. Finished chunks do not see the new one. Auto: on with the adapter, off without. Off sends the finished chunks as condition rows every step. Not with a camera move.", "when": _ON},
    "steps": {"type": "int", "default": 8, "min": 0, "max": 60, "label": "Steps per chunk", "ui": "slider",
              "hint": "Without the adapter every chunk runs the sampler's whole step count, so a clip costs chunks times that. 0 keeps the sampler's count; 8 is the default and much faster. The adapter always uses 4.", "when": _ON},
    "continue_wording": {"type": "bool", "default": True, "label": "Continue wording",
                         "hint": "Every chunk after the first reads the prompt with a short lead-in saying the video continues without a cut. Without it each chunk may play the whole prompt from its start again. A long story in one prompt still repeats: use Timed prompts to say what happens when.", "when": _ON},
    "timed": {"type": "multiline", "default": "", "label": "Timed prompts",
              "hint": "One line per change, from that time on: '30: the new prompt' (seconds) or '1:30: the new prompt'. Before the first line the job's own prompt is used. The finished chunks stay in view, so the clip moves on from them.", "when": _ON},
    "anchor": {"type": "bool", "default": True, "label": "Keep the first frame in view",
               "hint": "Once the first chunk is out of view, its first frame stays as a reference, so the look does not drift.", "when": _ON},
    "adapter": {"type": "model", "kind": "spark_adapter", "default": "", "optional": True, "label": "SparkStreamer adapter file",
                "hint": "Alibaba's SparkStreamer-H3 adapter (adapter.pt, in the loras or spark folder). It makes each chunk in 4 steps and wants the last 5 chunks in view. A base other than MiniMax-H3 as it was trained is untested.", "when": _ON},
    "camera": {"type": "enum", "options": [{"value": v, "label": v.capitalize()} for v in ("static", "pan", "dolly", "orbit")], "default": "static", "label": "Camera move",
               "hint": "Experimental, adapter only. The adapter was trained with camera poses; this gives it a simple move to follow. Static leaves the camera out.", "when": _ON},
    "camera_amount": {"type": "float", "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.1, "label": "Camera move amount",
                      "hint": "Pan and orbit: 20 degrees a second per unit. Dolly: units a second along the view.", "when": _ON},
    "mix_forcing": {"type": "bool", "default": False, "label": "Mix Forcing",
                    "hint": "Experimental. For the Mix Forcing LoRA (load it in the LoRA list): each chunk follows that LoRA's training: one prompt per "
                            "chunk (use Timed prompts), the reference picture in every chunk, up to 12 finished chunks kept. Uses this run's own "
                            "sampler and steps. Not with the SparkStreamer adapter.", "when": _ON},
    "mix_history": {"type": "int", "default": 12, "min": 1, "max": 12, "label": "Mix Forcing: past chunks kept", "ui": "slider",
                    "hint": "The LoRA was trained with up to 12. Fewer use less memory.", "when": {"enabled": True, "mix_forcing": True}},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05, "label": "Adapter strength", "ui": "slider",
                 "hint": "How strongly the adapter's LoRA is added.", "when": {"enabled": True}},
    "every": {"type": "int", "default": 1, "min": 1, "max": 20, "label": "Show it every N chunks", "ui": "slider",
              "hint": "How often the longer video is sent to the app while it grows. 1 is after every chunk.", "when": _ON},
}
