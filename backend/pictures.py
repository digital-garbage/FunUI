"""Picture files as tensors: [1, H, W, 3] floats in 0..1, channels last."""

import torch


def size(path) -> tuple:
    """(width, height) of the picture as it is shown, read from its header."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        return (h, w) if im.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (w, h)


def load(path, width: int = 0, height: int = 0, stretch: bool = True):
    """The picture at `path`. With a size: stretched to it, or (stretch=False) cropped to cover it. Without: as it is."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if width and height:
            im = im.resize((width, height), Image.LANCZOS) if stretch else ImageOps.fit(im, (width, height), Image.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)
