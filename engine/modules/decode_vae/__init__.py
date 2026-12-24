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
             "hint": "Choose a decoder such as CrispVAE or Sol-H3-VAE. The main video VAE still encodes references. Streaming computes the CrispVAE anchor over each decode window. "
                     "None decodes with the model's own VAE."},
}
