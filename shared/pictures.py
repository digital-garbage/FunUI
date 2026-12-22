"""How a picture file is read, the same for the Media window, the run's size and the model: upright, 8 bits a channel."""

TURNED = (5, 6, 7, 8)          # EXIF orientations that lay the picture on its side
ORIENTATION = 0x0112


def shown_size(im) -> tuple:
    """(width, height) of an open PIL picture as it is shown, from its header alone."""
    w, h = im.size
    return (h, w) if im.getexif().get(ORIENTATION, 1) in TURNED else (w, h)


def upright(im):
    """An open PIL picture turned as its camera noted, in RGB. 16-bit grey (scans, depth maps) is scaled down: a plain convert clips it to white."""
    from PIL import ImageOps
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I"):
        im = im.convert("I")
        if im.getextrema()[1] > 255:
            im = im.point(lambda v: v * (1 / 257) + 0.5)
        im = im.convert("L")
    return im.convert("RGB")
