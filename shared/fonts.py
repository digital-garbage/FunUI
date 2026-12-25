"""A font that can draw a text: the one asked for, or one of this computer's with more scripts when that lacks some of the characters."""

from __future__ import annotations

import os
import unicodedata

#: Fonts with many scripts, tried in this order.
WIDE = ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        *(os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", name) for name in ("segoeui.ttf", "arial.ttf", "msyh.ttc", "msgothic.ttc", "malgun.ttf"))]


def lacks(font, text: str) -> list[str]:
    """The characters of `text` this font draws as its empty box."""
    def drawn(ch):
        mask = font.getmask(ch)
        return mask.size, bytes(mask)
    box = drawn("\U0010fffe")
    # Joiners and variation marks have no picture of their own.
    return [ch for ch in dict.fromkeys(text) if not ch.isspace() and unicodedata.category(ch) not in ("Cf", "Mn", "Cc") and drawn(ch) == box]


def covering(font, text: str, px: int):
    """-> (`font` or a wider one that draws more of `text` at `px`, the characters it still lacks)."""
    from PIL import ImageFont
    missing = lacks(font, text)
    for path in WIDE if missing else ():
        try:
            other = ImageFont.truetype(path, px)
        except OSError:
            continue
        left = lacks(other, text)
        if len(left) < len(missing):
            font, missing = other, left
        if not missing:
            break
    return font, missing


def plain(text: str, px: int):
    """`covering` for Pillow's own font, which has the English letters and little else."""
    from PIL import ImageFont
    try:
        font = ImageFont.load_default(size=px)                # a scalable font (Pillow 10.1+)
    except TypeError:
        font = ImageFont.load_default()                       # an older Pillow: a small fixed one
    return covering(font, text, px)
