"""Codec pruning: which tokens of a reference the model reads, decided by what a video encoder has to spend on them.

Written from the paper (CodecOPSD, Wang et al., arXiv 2611.31184, section 3.2 and supplement B). The reference is encoded with x264 and
decoded again, both through PyAV. Three things are read per token, a square of 32 x 32 pixels in one token frame:

* motion: the longest motion vector that touches it, in pixels. A block the encoder skipped counts as still;
* residual: how far its decoded brightness is from what the encoder could predict, averaged over the square. For a moving block the
  prediction is the previous decoded frame, moved by the block's vector. For a block without a vector it is the better of the three simple
  predictions from the pixels above and to the left of it;
* the decision: a token with neither motion nor residual above its threshold is left out. When a clip must lose a fixed share, tokens go in
  the order of residual rank x (1 + motion rank), the smallest first.
"""

import io
from fractions import Fraction

import numpy as np
import torch

TOKEN = 32                          # pixels: the VAE of MiniMax H3 shrinks by 16 and a token is two of its cells wide
RATE = 16                           # frames a second the encoder is told
# The paper's values. Motion is in pixels at 480 x 640 and grows with the picture; residual is in brightness steps of 255.
CLIP = {"motion": 5.0, "residual": 1.0, "options": {"preset": "ultrafast", "crf": "33"}, "keyframe": 250}
PICTURE = {"residual": 1.5, "options": {"preset": "superfast", "crf": "35"}, "keyframe": 1}
X264 = "scenecut=0:bframes=0:ref=1:aq-mode=0:no-deblock=1"          # without deblocking a decoded frame is exactly prediction + residual


def token_frames(count: int) -> list:
    """The first frame of each token frame. H3's VAE takes 17 frames at a time: the first alone, then four by four."""
    return [i for i in range(count) if i % 17 == 0 or i % 17 % 4 == 1]


def _encoded(rgb: np.ndarray, how: dict) -> io.BytesIO:
    import av
    frames, height, width, _ = rgb.shape
    file = io.BytesIO()
    with av.open(file, "w", format="matroska") as out:
        stream = out.add_stream("libx264", rate=RATE)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = width, height, "yuv444p"
        every = how["keyframe"]
        coder.options = {**how["options"], "x264-params": f"keyint={every}:min-keyint={every}:threads={max(1, height // 32)}:{X264}"}
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(rgb[i], format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, RATE)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    file.seek(0)
    return file


def _vectors_flag():
    """PyAV's flag that asks the decoder for its motion vectors (older versions spell it in capitals), or None."""
    from av.codec.context import Flags2
    return getattr(Flags2, "export_mvs", None) or getattr(Flags2, "EXPORT_MVS", None)


def _decoded(file):
    """Yields (brightness [H, W] float32, vectors or None) for each frame."""
    import av
    with av.open(file) as box:
        stream = box.streams.video[0]
        stream.codec_context.flags2 |= _vectors_flag()
        for frame in box.decode(stream):
            plane = frame.planes[0]
            luma = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:frame.height, :frame.width].astype(np.float32)
            side = frame.side_data.get("MOTION_VECTORS")
            yield luma, side.to_ndarray() if side is not None and len(side) else None


def _vector_maps(vectors, height: int, width: int):
    """-> (dx, dy, known), one value per 4 x 4 pixels, where `known` says that the block came with a vector."""
    rows, cols = height // 4, width // 4
    dx, dy, known = np.zeros((rows, cols), np.float32), np.zeros((rows, cols), np.float32), np.zeros((rows, cols), bool)
    if vectors is None:
        return dx, dy, known
    for w, h in set(zip(vectors["w"].tolist(), vectors["h"].tolist())):
        v = vectors[(vectors["w"] == w) & (vectors["h"] == h)]
        y = (v["dst_y"].astype(int) - h // 2)[:, None, None] // 4 + np.arange(h // 4)[None, :, None]
        x = (v["dst_x"].astype(int) - w // 2)[:, None, None] // 4 + np.arange(w // 4)[None, None, :]
        y, x = np.broadcast_arrays(y, x)
        inside = (y >= 0) & (y < rows) & (x >= 0) & (x < cols)
        scale = np.maximum(v["motion_scale"], 1).astype(np.float32)
        for target, along in ((dx, v["motion_x"]), (dy, v["motion_y"])):
            target[y[inside], x[inside]] = np.broadcast_to((along / scale)[:, None, None], y.shape)[inside]
        known[y[inside], x[inside]] = True
    return dx, dy, known


def _expected(dx: np.ndarray, dy: np.ndarray, known: np.ndarray) -> np.ndarray:
    """bool per 16 x 16 block: its vector is the one H.264 works out from the blocks around it, so the encoder did not have to send it."""
    rows, cols = dx.shape[0] // 4, dx.shape[1] // 4
    field = np.zeros((3, dx.shape[0] + 1, dx.shape[1] + 2), np.float32)                 # a border of blocks without a vector around the frame
    field[:, 1:, 1:-1] = np.stack([dx, dy, known])
    y, x = np.arange(rows)[:, None] * 4 + 1, np.arange(cols)[None, :] * 4 + 1
    own, left, above, right, corner = field[:, y, x], field[:, y, x - 1], field[:, y - 1, x], field[:, y - 1, np.minimum(x + 4, dx.shape[1] + 1)], field[:, y - 1, x - 1]
    right = np.where(np.arange(cols) == cols - 1, corner, right)                        # past the right edge the block above and to the left stands in
    three = np.stack([left, above, right])
    middle = np.sort(three[:, :2], axis=0)[1]
    alone = three[:, 2].sum(0) == 1
    middle = np.where(alone, (three[:, :2] * three[:, 2:3]).sum(0), middle)
    still = lambda block: (block[2] == 1) & (block[0] == 0) & (block[1] == 0)
    middle[:, still(left) | still(above)] = 0.0
    middle[:, 0, :] = middle[:, :, 0] = 0.0
    whole = np.ones((rows, cols), bool)
    for part in (dx, dy, known):
        cells = part.reshape(rows, 4, cols, 4)
        whole &= cells.max((1, 3)) == cells.min((1, 3))
    return whole & (own[2] == 1) & (own[0] == middle[0]) & (own[1] == middle[1])


def _moved(before: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """The previous frame with every block taken from where its vector points; places between pixels are blended."""
    height, width = before.shape
    out = before.copy()
    dx, dy = (np.repeat(np.repeat(m, 4, 0), 4, 1) for m in (dx, dy))
    y, x = np.nonzero((dx != 0) | (dy != 0))
    if not len(y):
        return out
    fy, fx = np.clip(y + dy[y, x], 0, height - 1), np.clip(x + dx[y, x], 0, width - 1)
    y0, x0 = fy.astype(int), fx.astype(int)
    y1, x1 = np.minimum(y0 + 1, height - 1), np.minimum(x0 + 1, width - 1)
    ay, ax = fy - y0, fx - x0
    out[y, x] = (before[y0, x0] * (1 - ax) + before[y0, x1] * ax) * (1 - ay) + (before[y1, x0] * (1 - ax) + before[y1, x1] * ax) * ay
    return out


def _from_neighbours(luma: np.ndarray, size: int = 8) -> np.ndarray:
    """|brightness - prediction| for blocks drawn without another frame: the best of copying the row above, the column to the left, or their mean."""
    height, width = luma.shape
    rows, cols = height // size, width // size
    blocks = luma.reshape(rows, size, cols, size).transpose(0, 2, 1, 3)
    above, left = np.empty((rows, cols, size), np.float32), np.empty((rows, cols, size), np.float32)
    above[1:], left[:, 1:] = blocks[:-1, :, -1, :], blocks[:, :-1, :, -1]
    above[0], left[:, 0] = left[0].mean(-1, keepdims=True) if cols > 1 else 128.0, 128.0
    above[0, 0] = 128.0
    left[1:, 0] = above[1:, 0].mean(-1, keepdims=True)
    mean = (above.mean(-1) + left.mean(-1)) / 2
    tries = np.stack([np.abs(blocks - above[:, :, None, :]), np.abs(blocks - left[:, :, :, None]), np.abs(blocks - mean[:, :, None, None])])
    best = tries.sum((-1, -2)).argmin(0)
    return np.take_along_axis(tries, best[None, :, :, None, None], 0)[0].transpose(0, 2, 1, 3).reshape(height, width)


def spent(rgb: np.ndarray, how: dict):
    """-> (motion, residual), float32 [token frames, rows, columns]: what the encoder had to spend on every token."""
    count, height, width, _ = rgb.shape
    rows, cols = height // TOKEN, width // TOKEN
    motion, residual, before = np.zeros((count, rows, cols), np.float32), np.zeros((count, rows, cols), np.float32), None
    for i, (luma, vectors) in enumerate(_decoded(_encoded(rgb, how))):
        dx, dy, known = _vector_maps(vectors if before is not None else None, height, width)
        off = np.zeros_like(luma)
        if known.any():
            off = np.abs(luma - _moved(before, dx, dy))
        if not known.all():
            alone = np.repeat(np.repeat(~known, 4, 0), 4, 1)
            off[alone] = _from_neighbours(luma)[alone]
        length, cell = np.hypot(dx, dy), TOKEN // 4
        exact = off.reshape(height // 16, 16, width // 16, 16).max((1, 3)) == 0
        length[np.repeat(np.repeat(exact & _expected(dx, dy, known), 4, 0), 4, 1)] = 0.0
        motion[i] = length.reshape(rows, cell, cols, cell).max((1, 3))
        residual[i] = off.reshape(rows, TOKEN, cols, TOKEN).mean((1, 3))
        before = luma
    first = token_frames(count)
    return np.maximum.reduceat(motion, first), np.maximum.reduceat(residual, first)


def _rank(values: np.ndarray) -> np.ndarray:
    """Where each value stands among all of them, 0 to 1. Equal values share the middle of their places."""
    order = np.sort(values, axis=None)
    return (np.searchsorted(order, values, "left") + np.searchsorted(order, values, "right") - 1) / 2 / max(1, order.size - 1)


def keep_mask(rgb: np.ndarray, clip: bool, share: float = 0.7) -> torch.Tensor:
    """uint8 RGB frames [T, H, W, 3], sides in whole tokens -> bool [token frames, rows, columns], True where the token stays.

    A picture loses what is flat. A clip loses what is still and flat, and at least `share` of its tokens. One token always stays."""
    count, height, width, _ = rgb.shape
    if height % TOKEN or width % TOKEN:
        raise ValueError(f"a reference of {width}x{height} pixels is not a multiple of {TOKEN}")
    how = CLIP if clip else PICTURE
    motion, residual = spent(rgb, how)
    if clip:
        keep = (motion >= how["motion"] * (height * width / (480 * 640)) ** 0.5) | (residual > how["residual"])
    else:
        keep = residual > how["residual"] * (1024 / max(1024, min(height, width))) ** 0.5          # a big picture spreads the same detail thinner
    most = max(1, round((1.0 - share) * keep.size))
    if clip and 0.0 < share < 1.0 and keep.sum() > most:
        worth = _rank(residual) * (1.0 + _rank(motion))
        keep = np.zeros(keep.size, bool)
        keep[np.argsort(-worth, axis=None, kind="stable")[:most]] = True
        keep = keep.reshape(worth.shape)
    if not keep.any():
        keep.flat[int(residual.argmax())] = True
    return torch.from_numpy(keep)


def as_bytes(frames: torch.Tensor) -> np.ndarray:
    """The 0..1 frames of a reference as the uint8 ones the encoder takes."""
    return (frames.float().clamp(0, 1) * 255).round().byte().cpu().numpy()


def available() -> bool:
    """Whether this machine's PyAV can write x264 and give the motion vectors back."""
    try:
        import av
        return "libx264" in av.codecs_available and _vectors_flag() is not None
    except Exception:  # noqa: BLE001
        return False
