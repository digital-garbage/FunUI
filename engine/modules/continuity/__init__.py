"""Continuity: a shot that follows another starts from where the other ended.

A scene that follows another starts from the last picture of the clip before it, so the shot carries on
instead of starting from nothing. The picture is taken from the finished render (never invented), saved in the media bin, and added to the
scene's references for the run, in the next free reference slot. This module only holds the choices; the work is the editor's, which asks the
render tools on this computer for the frame.

The end of the clip before can also go on as a video (with its sound) and/or as a sound alone: the last N frames, counted at the frame rate the
clip was generated at and cut from the frames as generated, before any upscale or interpolation.

A clip that ends in a fade to black has no picture to continue from, so such a shot starts without one and says so, rather than starting black.
"""

CONTRACT = 2
ID = "continuity"
TITLE = "Continuity"
SIDE = "client"
MOUNT = "settings.general"
CATEGORY = "continuity"
STATUS = "experimental"
REQUIRES = ["video_stream", "references"]
ROLES = ["assets.reference_1"]        # a pipeline with no reference input has nothing to continue through

SETTINGS = {
    "motion": {
        "type": "bool", "default": False, "label": "Continue motion from previous scene",
        "hint": "Uses a short overlap from the previous scene when generating with MiniMax H3. The overlap is removed from the result.",
        "home": "project",
    },
    "motion_sound": {
        "type": "bool", "default": False, "label": "Include sound",
        "hint": "Also uses sound from the previous scene to guide the new scene's sound.",
        "home": "project",
    },
    "carry": {
        "type": "bool", "default": True,
        "label": "Pass the last frame of previous scene as reference into next scene",
        "hint": "Passes the last frame of the scene before it into the model, in the next free reference slot, so the shot carries on. Not used when all enhancements are disabled.",
        "home": "project",          # drawn in Project settings, not on the Engine page
    },
    "tail_video": {
        "type": "bool", "default": False,
        "label": "Pass the end of the previous scene as a video reference",
        "hint": "Passes the last frames of the scene before it, with their sound, as a video reference. Taken as generated, before any upscale or interpolation.",
        "home": "project",
    },
    "tail_audio": {
        "type": "bool", "default": False,
        "label": "Pass the sound of the previous scene's end as a sound reference",
        "hint": "Passes only the sound of the same stretch as a sound reference. Tick both to carry the video and the sound separately.",
        "home": "project",
    },
    "tail_seconds": {
        "type": "float", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.1, "ui": "number",
        "label": "Carry-over length (seconds)",
        "hint": "How much of the end is passed on. Seconds and frames follow each other at the frame rate the clips are generated at.",
        "home": "project", "sync": {"with": "tail_frames", "per_second": True},
    },
    "tail_frames": {
        "type": "int", "default": 48, "min": 1, "max": 1000, "step": 1, "ui": "number",
        "label": "Carry-over length (frames)",
        "hint": "The same length counted in frames at the generation frame rate, not the interpolated one.",
        "home": "project", "sync": {"with": "tail_seconds", "per_second": False},
    },
}
