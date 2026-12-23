"""Decode-only VAE: a second VAE file that does only the final decode, for a faster or better decoder.

Ported from v5's VAE loader option. MiniMax H3's Sol-H3-VAE decodes a whole clip at once, about 2.5 times
faster than the stock decoder. Everything else that needs a VAE (encoding references) keeps the model's own.
With no file picked it is inactive.
"""

CONTRACT = 2
ID = "decode_vae"
TITLE = "Decode-only VAE"
SIDE = "server"
STATION = "decode"
MOUNT = "station.decode_vae"
CATEGORY = "post"
STATUS = "experimental"
REQUIRES = ["video_stream"]

SETTINGS = {
    "file": {"type": "model", "kind": "vae", "fits": "h3:video_vae", "default": "", "label": "Decode-only VAE",
             "hint": "A separate VAE used only for the final decode, such as Sol-H3-VAE, which decodes faster than the model's own. "
                     "None decodes with the model's own VAE."},
}
