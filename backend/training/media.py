"""Pictures and clips as tensors for the trainer: sized to a bucket, cropped to cover it. Blocking."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from shared import clips

READS = 3                # goes up when the same file is read into other pictures or sound, so nothing encoded the old way is used again


def bucket_for(aspect: float, resolution: int, step: int) -> tuple[int, int]:
    """(width, height) with about resolution x resolution pixels, the aspect of `aspect` (width / height) and sides a multiple of `step`."""
    area = float(resolution) ** 2
    w = math.sqrt(area * aspect)
    h = w / aspect
    snap = lambda v: max(step, int(round(v / step)) * step)
    return snap(w), snap(h)


def buckets_for(aspects, resolution: int, step: int) -> list[tuple[int, int]]:
    """One (width, height) per aspect: the bucket of the median aspect for all of them, so they share one shape."""
    if not aspects:
        return []
    return [bucket_for(sorted(aspects)[len(aspects) // 2], resolution, step)] * len(aspects)


def cover(img, width: int, height: int):
    """A PIL image scaled to cover width x height, then centre-cropped to exactly that."""
    from PIL import Image
    scale = max(width / img.width, height / img.height)
    w, h = max(width, round(img.width * scale)), max(height, round(img.height * scale))
    img = img.resize((w, h), Image.LANCZOS)
    left, top = (w - width) // 2, (h - height) // 2
    return img.crop((left, top, left + width, top + height))


def to_tensor(imgs) -> torch.Tensor:
    """PIL RGB images of one size -> float [N, H, W, 3] in 0..1."""
    import numpy as np
    return torch.from_numpy(np.stack([np.asarray(i.convert("RGB"), dtype=np.float32) / 255.0 for i in imgs]))


def turned(frame) -> int:
    """How far a clip's frame has to be turned to stand upright: 0, 90, 180 or 270 degrees against the clock (a phone stores its clips lying down)."""
    return round((getattr(frame, "rotation", 0) or 0) / 90) * 90 % 360


def upright_frame(frame):
    """A decoded frame as a PIL RGB image, the way a player shows it."""
    from PIL import Image
    img, turn = frame.to_image().convert("RGB"), turned(frame)
    return img.transpose({90: Image.ROTATE_90, 180: Image.ROTATE_180, 270: Image.ROTATE_270}[turn]) if turn else img


def size_of(path, kind: str) -> tuple[int, int]:
    """(width, height) as shown, without decoding the whole file."""
    if kind == "image":
        from PIL import Image

        from shared.pictures import shown_size
        with Image.open(path) as img:
            return shown_size(img)
    import av
    with av.open(str(path)) as box:
        s = box.streams.video[0]
        w, h = int(s.codec_context.width), int(s.codec_context.height)
        first = next(box.decode(s), None)                 # the note to turn it comes with the frames
        return (h, w) if first is not None and turned(first) in (90, 270) else (w, h)


def frames_at(path, fps: float) -> int:
    """How many frames a clip gives when read at `fps` (0 = its own rate)."""
    import av
    with av.open(str(path)) as box:
        s = box.streams.video[0]
        src = clips.rate_of(s)
        step = src / (float(fps) if fps else src)
        total = clips.count_frames(box, s)
    return int((total - 1) / step) + 1 if total else 0


def clip_frames(path, frames: int, fps: float, start: str, width: int, height: int):
    """[frames, H, W, 3] float 0..1 taken in order from the clip at `fps` (0 = the clip's own rate), plus the second the first of them is at.

    Raises ValueError, naming the numbers, when the clip is shorter than the frames asked for.
    """
    import av
    with av.open(str(path)) as box:
        s = box.streams.video[0]
        src = clips.rate_of(s)
        rate = float(fps) if fps else src
        step = src / rate
        total = clips.count_frames(box, s) if start == "middle" else 0
        span = math.ceil((frames - 1) * step) + 1
        first = max(0, (total - span) // 2) if start == "middle" and total else 0
        want = [first + int(round(i * step)) for i in range(frames)]
        need = set(want)
        got: dict[int, object] = {}
        for index, frame in enumerate(box.decode(s)):
            if index in need:
                got[index] = cover(upright_frame(frame), width, height)
            if index >= want[-1]:
                break
    missing = [i for i in want if i not in got]
    if missing:
        raise ValueError(f"{Path(path).name} is too short: it needs {want[-1] + 1} frames at {rate:g} fps and has {len(got)} there (its own rate is {src:g} fps)")
    return to_tensor([got[i] for i in want]), first / src


def read_audio(path, seconds: float, start_seconds: float = 0.0):
    """(waveform [1, channels, samples], sample rate) for `seconds` of the clip's sound, or None when it has none."""
    import av
    import numpy as np
    with av.open(str(path)) as box:
        if not box.streams.audio:
            return None
        s = box.streams.audio[0]
        rate = int(s.rate or s.codec_context.sample_rate)
        chunks, late = [], 0.0
        for frame in box.decode(s):
            if not chunks and frame.time:
                late = max(0.0, frame.time - (box.start_time or 0) / av.time_base)          # the sound starts after the picture does
            arr = frame.to_ndarray()
            if arr.dtype.kind == "u":                         # 8-bit sound has its silence in the middle
                arr = (arr.astype(np.float32) - 128.0) / 128.0
            elif arr.dtype.kind == "i":                       # 16-bit, or 24-bit and 32-bit (both arrive as 32-bit)
                arr = (arr / -float(np.iinfo(arr.dtype).min)).astype(np.float32)
            else:
                arr = arr.astype(np.float32)
            if frame.format.is_planar:
                chunks.append(arr)
            else:
                chunks.append(arr.reshape(-1, len(frame.layout.channels)).T)
    if not chunks:
        return None
    wave = np.concatenate(chunks, axis=1)
    if late:
        wave = np.pad(wave, ((0, 0), (round(late * rate), 0)))
    a, b = int(start_seconds * rate), int((start_seconds + seconds) * rate)
    wave = wave[:, a:b]
    if wave.shape[1] < int(seconds * rate):
        wave = np.pad(wave, ((0, 0), (0, int(seconds * rate) - wave.shape[1])))
    return torch.from_numpy(wave.copy())[None], rate


def picture(path):
    """A picture file as an upright PIL RGB image, however the file is named (the store names it by its content)."""
    from PIL import Image

    from shared.pictures import upright
    with Image.open(path) as img:
        return upright(img)
