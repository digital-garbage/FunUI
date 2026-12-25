"""Clarity sharpens decoded video frames before colour adjustments and watermarking."""

CONTRACT = 2
ID = "clarity"
TITLE = "Clarity"
SIDE = "server"
STATION = "post"
MOUNT = "settings.general"
CATEGORY = "post"
STATUS = "experimental"
REQUIRES = ["video_stream"]
AFTER = ["cut_opening"]
BEFORE = ["output_save"]
HOOKS = []
SWITCH = "enabled"

SETTINGS = {
    "enabled": {
        "type": "bool", "default": False, "label": "Clarity",
        "hint": "Acts on the finished frames, after all steps are done, before the video is saved. Sharpens soft edges and texture. Replaces edge smoothing while on. Sharpness acts earlier, while the picture forms.",
    },
    "edges": {
        "type": "float", "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
        "label": "Edge definition", "when": {"enabled": True},
        "hint": "Makes transitions along outlines steeper. Lower this if moving edges shimmer.",
    },
    "detail": {
        "type": "float", "default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
        "label": "Fine detail", "when": {"enabled": True},
        "hint": "Brings out low-contrast texture such as hair and fabric. High values can emphasize grain.",
    },
    "noise": {
        "type": "float", "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05, "ui": "slider",
        "label": "Noise protection", "when": {"enabled": True},
        "hint": "Leaves small brightness differences alone. Raise this for noisy footage.",
    },
    "halo": {
        "type": "bool", "default": True, "label": "Halo protection", "when": {"enabled": True},
        "hint": "Keeps each sharpened value within the range of its immediate neighbours.",
    },
    "colour": {
        "type": "bool", "default": True, "label": "Preserve colours", "when": {"enabled": True},
        "hint": "Adjusts brightness equally across red, green and blue. Turn off to sharpen each channel separately.",
    },
}
