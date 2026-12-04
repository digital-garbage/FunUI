"""Streaming generation: the clip is made chunk by chunk and the video grows while the run goes on.

Each chunk is 5 latent frames (17 video frames). It is sampled with the last few finished chunks, and their sound, laid in front of it as
condition blocks, so the clip continues instead of restarting. After each chunk (or every few) the longer video is sent to the app,
which swaps it in for the shorter one: Watch live, beside the progress bar, plays it. Stop keeps what is finished.
Experimental: the model was never trained to continue a clip this way, so how well the chunks join is untested. Modules that finish a
whole clip (Second pass, post-processing, interpolation) do not apply to a streamed run.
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

_ON = {"enabled": True}
SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Streaming",
                "hint": "Makes the clip chunk by chunk and shows the video while it grows. The length is made in chunks of 17 frames."},
    "history": {"type": "int", "default": 2, "min": 1, "max": 5, "label": "Past chunks in view", "ui": "slider",
                "hint": "How many finished chunks each new chunk sees. More keeps motion and look together but each chunk costs more.", "when": _ON},
    "anchor": {"type": "bool", "default": True, "label": "Keep the first frame in view",
               "hint": "Once the first chunk is out of view, its first frame stays as a reference, so the look does not drift.", "when": _ON},
    "adapter": {"type": "model", "kind": "spark_adapter", "default": "", "label": "SparkStreamer adapter file",
                "hint": "Alibaba's SparkStreamer-H3 adapter (adapter.pt, in the loras or spark folder). It makes each chunk in 4 steps and wants the last 5 chunks in view. Camera control is not ported, and a base other than MiniMax-H3 as it was trained is untested.", "when": _ON},
    "strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05, "label": "Adapter strength", "ui": "slider",
                 "hint": "How strongly the adapter's LoRA is added.", "when": {"enabled": True}},
    "every": {"type": "int", "default": 1, "min": 1, "max": 20, "label": "Show it every N chunks", "ui": "slider",
              "hint": "How often the longer video is sent to the app while it grows. 1 is after every chunk.", "when": _ON},
}
