"""How a picture file or a clip's picture is read, the same for the Media window, the run's size and the model: upright, square pixels, 8 bits a channel."""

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


def square(w: int, h: int, sar=None) -> tuple:
    """(width, height) in square pixels of a picture stored as w x h. `sar`: how much wider than high one stored pixel is, a number or "16:11" (some
    cameras and discs store fewer, wider pixels); nothing or 0 reads as square."""
    try:
        a, _, b = str(sar or 1).replace("/", ":").partition(":")
        wide = float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        wide = 1.0
    return (max(1, round(w * wide)) if 0 < wide < 100 else w, h)


def turned(frame) -> int:
    """How far a clip's frame has to be turned to stand upright: 0, 90, 180 or 270 degrees against the clock (a phone stores its clips lying down)."""
    return round((getattr(frame, "rotation", 0) or 0) / 90) * 90 % 360


def clip_size(stream, first) -> tuple:
    """(width, height) of a PyAV video stream as a player shows it. `first`: its first decoded frame, which carries the note to turn it, or None."""
    w, h = square(int(stream.codec_context.width), int(stream.codec_context.height), getattr(stream, "sample_aspect_ratio", None))
    return (h, w) if first is not None and turned(first) in (90, 270) else (w, h)


def upright_frame(frame, sar=None):
    """A decoded PyAV frame as a PIL RGB image, the way a player shows it."""
    from PIL import Image
    img, turn = frame.to_image().convert("RGB"), turned(frame)
    size = square(img.width, img.height, sar)
    if size != img.size:
        img = img.resize(size, Image.LANCZOS)
    return img.transpose({90: Image.ROTATE_90, 180: Image.ROTATE_180, 270: Image.ROTATE_270}[turn]) if turn else img
