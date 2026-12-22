"""How a picture file is read, the same for the Media window, the run's size and the model: upright, 8 bits a channel."""

TURNED = (5, 6, 7, 8)          # EXIF orientations that lay the picture on its side
ORIENTATION = 0x0112


def shown_size(im) -> tuple:
    """(width, height) of an open PIL picture as it is shown, from its header alone."""
    w, h = im.size
    return (h, w) if im.getexif().get(ORIENTATION, 1) in TURNED else (w, h)


def upright(im):
    """An open PIL picture turned as its camera noted, in RGB. 16-bit and floating point grey (scans, depth maps) is scaled to 8 bits: a plain
    convert clips it to white or black."""
    from PIL import ImageOps
    deep = im.mode.startswith("I;16")
    im = ImageOps.exif_transpose(im)
    if im.mode == "F":
        top = im.getextrema()[1]                       # up to 2: a 0 to 1 picture with a few over-bright points, which clip to white
        im = im.point(lambda v: v * (255 if top <= 2 else 1 if top <= 255 else 1 / 257) + 0.5).convert("L")
    if im.mode.startswith("I"):
        im = im.convert("I")
        if deep or im.getextrema()[1] > 255:           # a file that only says "whole numbers" is judged by its brightest one
            im = im.point(lambda v: v * (1 / 257) + 0.5)
        im = im.convert("L")
    return im.convert("RGB")
