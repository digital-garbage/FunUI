"""Post look on this computer: a watermark picture is read here and goes with the run (a small RGBA array)."""

import numpy as np

from client import learning

MAX_SIDE = 1024


def prepare(run):
    if run.settings.get("watermark") != "picture":
        return {}, {}
    path = str(run.settings.get("watermark_picture") or "").strip()
    if not path:
        raise LookupError("Watermark is set to Picture but no picture is picked")
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGBA")
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE))
            return {"picture": learning.pack_array(np.asarray(im, dtype=np.uint8))}, {}
    except Exception as exc:                                   # noqa: BLE001 -- a damaged file raises whatever PIL raises
        raise LookupError(f"the Watermark picture could not be read ({exc})") from None
