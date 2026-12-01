"""Cut the opening: let the starting image do its job, then remove it from the clip.

Ported from v5. An i2v anchor pinned at full strength transfers identity, style and composition better than anything that softens it, but it
is also literally the first frame you see, so every i2v shot opens on the exact reference still. Generate normally, then drop N frames off the
front, and the sound by the same amount of time. Cut on DECODED frames, never on the latent (a causal video VAE decodes latent frame 0 as the
time origin, and H3's latent sits on a 5k+2 grid, so most cut counts leave a length the VAE cannot decode). Nothing is regrown to replace
what is cut: the clip just comes out shorter, and one frame always stays.
"""

CONTRACT = 2
ID = "cut_opening"
TITLE = "Cut opening"
SIDE = "server"
STATION = "post"
MOUNT = "settings.general"
CATEGORY = "post"
STATUS = "proven"
REQUIRES = ["video_stream"]
HOOKS = []
SWITCH = "enabled"

SETTINGS = {
    "enabled": {"type": "bool", "default": False, "label": "Cut the opening",
                "hint": "Removes the first frames of the finished clip (and the same stretch of sound). Useful after a start picture."},
    "frames": {"type": "int", "default": 0, "min": 0, "max": 4096, "label": "Frames to cut",
               "hint": "How many frames to cut off the front. 0 = keep everything.", "when": {"enabled": True}},
}
