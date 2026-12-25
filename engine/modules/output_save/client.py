"""Post look on this computer: a watermark picture is read here and goes with the run (a small RGBA array)."""

import numpy as np

from client import learning

MAX_SIDE = 1024


def prepare(run):
    """A picture that cannot be read costs the watermark and nothing else: the look and the save settings of this part still go with the run."""
    if run.settings.get("watermark") != "picture":
        return {}, {}
    try:
        return {"picture": learning.pack_array(_picture(str(run.settings.get("watermark_picture") or "").strip()))}, {}
    except LookupError as exc:
        run.note(f"{exc}, so the video has no watermark")
        return {}, {}


def _picture(path):
    if not path:
        raise LookupError("Watermark is set to Picture but no picture is picked")
    if path.startswith("media:"):                       # a picture chosen in Settings is kept with the media; its value names it
        from core import media
        found = media.path_for(path[6:])
        if found is None:
            raise LookupError("the Watermark picture is no longer kept by FunUI (choose it again)")
        path = str(found)
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGBA")
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE))
            return np.asarray(im, dtype=np.uint8)
    except Exception as exc:                                   # noqa: BLE001 -- a damaged file raises whatever PIL raises
        raise LookupError(f"the Watermark picture could not be read ({exc})") from None
