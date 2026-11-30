"""RTX Frame Generation: more frames for the finished clip, with NVIDIA's RTX Video Frame Generation (nvidia-vfx).

Ported from v5's Interpolate. It joins the job at the post station, after the decode: the picture gets
one to three in-between frames per pair (x2 to x4) and plays at that many times the frame rate, so the
length and the sound stay as they are (to within half a source frame: the last picture has no partner).
The server offers it only when nvidia-vfx 0.2+ is installed there.
"""

CONTRACT = 2
ID = "framegen"
TITLE = "RTX Frame Generation"
SIDE = "server"
STATION = "post"
MOUNT = "generation.output"
CATEGORY = "post"
STATUS = "experimental"
REQUIRES = ["video_stream"]
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "More frames (RTX Frame Generation)",
                "hint": "Adds in-between frames to the finished clip with NVIDIA's RTX Frame Generation. Same length and sound, "
                        "a higher frame rate. Needs an RTX card and nvidia-vfx on the server."},
    "multiplier": {"type": "enum", "default": "2", "options": [
        {"value": "2", "label": "x2"}, {"value": "3", "label": "x3"}, {"value": "4", "label": "x4"}],
        "label": "Frames", "ui": "segmented", "hint": "x2 turns 24 fps into 48 fps.", "when": {"enabled": True}},
    "mode": {"type": "enum", "default": "MEDIUM", "options": [
        {"value": "LOW", "label": "Fast"}, {"value": "MEDIUM", "label": "Balanced"}, {"value": "HIGH", "label": "Best"}],
        "label": "Quality", "ui": "segmented", "hint": "NVIDIA's quality mode: Best is slower.", "when": {"enabled": True}},
    "tenbit": {"type": "bool", "default": False, "label": "10-bit frames",
               "hint": "Hands the frames to NVIDIA in 10 bits per colour instead of 8 bits.", "when": {"enabled": True}},
}
