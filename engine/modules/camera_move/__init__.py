"""Camera move: pan and zoom the running latent from a chosen step (Deforum-like motion).

Ported from v5. From the chosen step on, the model sees the running picture moved per frame (panning and zooming a
little more each frame), and its answer is carried back into the original frame, so the sampler's state is never
moved. Cells the move uncovers get fresh noise at the current noise level. The last step returns the model's own
answer on the moved picture. Stands down for a start picture that is not empty (a start video or keyframes), batched
calls, one-frame videos and repeated steps. Only the picture is touched, never the sound.
"""

CONTRACT = 2
ID = "camera_move"
TITLE = "Camera move"
SIDE = "server"
STATION = "sample"
MOUNT = "generation.sampling"
CATEGORY = "sampling"
STATUS = "experimental"
REQUIRES = ["video_stream"]
HOOKS = ["model_call"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Camera move (Experimental)",
                "hint": "Deforum-like motion: the running picture is panned and zoomed from the chosen step on. Not applied with a start picture or keyframes, or with samplers that call the model twice per step (use euler-style sampling)."},
    "pan_x": {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "label": "Pan left / right", "ui": "slider",
              "hint": "Share of the frame the camera travels over the clip. Positive = right.", "when": {"enabled": True}},
    "pan_y": {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "label": "Pan up / down", "ui": "slider",
              "hint": "Positive = down.", "when": {"enabled": True}},
    "zoom": {"type": "float", "default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05, "label": "Zoom", "ui": "slider",
             "hint": "End scale. Above 1 moves in, below 1 moves out.", "when": {"enabled": True}},
    "focus_x": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Zoom aims at (x)", "ui": "slider",
                "hint": "Only matters when Zoom is not 1.", "when": {"enabled": True}},
    "focus_y": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "label": "Zoom aims at (y)", "ui": "slider",
                "hint": "Only matters when Zoom is not 1.", "when": {"enabled": True}},
    "step": {"type": "int", "default": 3, "min": 1, "max": 20, "label": "From step",
             "hint": "Earlier = stronger move; later = closer to a pan of the finished video.", "when": {"enabled": True}},
}
