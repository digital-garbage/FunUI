"""Codec pruning: which reference tokens MiniMax H3 is given, read from an H.264 re-encode of the reference.

A native port of the codec pruning of CodecOPSD (Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha and Zezhou
Cheng, "On-Policy Codec Distillation for Efficient All-in-One Video Generation", arXiv 2611.31184; code github.com/Kiteretsu77/CodecOPSD,
research licence, see NOTICE). The reference is re-encoded with x264 and decoded with their patched FFmpeg reader (the package
codecopsd-codec), which returns per 16 x 16 block the largest motion vector, the luma residual and whether the block was skipped.
A token (32 x 32 pixels in one token frame) is dropped when the codec spends neither motion nor residual on it. The settings and the
steps below are theirs, unchanged: their LoRA students were trained on exactly these masks, so nothing here may be tuned for speed.
"""

import os
import subprocess
import tempfile

import numpy as np
import torch

TOKEN = 32                          # one token = 32 x 32 pixels (the VAE's stride 16 times the patch size 2)
FPS = 16
# kind -> motion threshold in pixels at 480 x 640, mean |luma residual| threshold, x264 preset, crf, keyframe interval,
# and the short side the residual threshold is given at (None: the same at every size)
SETTINGS = {
    "video": {"motion_px": 5.0, "residual": 1.0, "preset": "ultrafast", "crf": 33, "gop": 250, "residual_short_side": None},
    "image": {"motion_px": 4.0, "residual": 1.5, "preset": "superfast", "crf": 35, "gop": 1, "residual_short_side": 1024},
}
PIX_FMT = "yuv444p"
X264_PARAMS = "scenecut=0:bframes=0:ref=1:aq-mode=0"
LAM = 1.0                           # priority drop: score = residual rank * (1 + LAM * motion rank)
DECODE_THREADS = min(8, os.cpu_count() or 1)


def available() -> bool:
    """Whether the two packages the masks need are here: the pinned x264 build and the patched reader."""
    try:
        import codecopsd_codec  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        return False
    return True


def frame_groups(num_frames: int):
    """The first pixel frame of every token frame of the VAE of MiniMax H3: 17-frame clips, each one frame and then groups of 4 (17n + 5 frames -> 5n + 2)."""
    starts = []
    for start in range(0, num_frames, 17):
        starts += [start, *range(start + 1, min(start + 17, num_frames), 4)]
    return starts


def _signals(rgb: np.ndarray, cfg: dict):
    """uint8 frames [T, H, W, 3] -> per token the largest motion (pixels) and mean |luma residual|, float32 [T', H / 32, W / 32] each."""
    from codecopsd_codec import read
    import imageio_ffmpeg
    t, h, w, _ = rgb.shape
    gop = cfg["gop"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reference.mp4")
        # x264's thread count changes its decisions: one thread per two macroblock rows is what the students were trained with
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                        "-i", "-", "-an", "-c:v", "libx264", "-preset", cfg["preset"], "-crf", str(cfg["crf"]), "-g", str(gop),
                        "-threads", str(max(1, (h + 15) // 16 // 2)), "-pix_fmt", PIX_FMT,
                        "-x264-params", f"keyint={gop}:min-keyint={gop}:{X264_PARAMS}", path],
                       input=memoryview(np.ascontiguousarray(rgb)).cast("B"), check=True)
        signals = read(path, t, h, w, DECODE_THREADS)
    motion, res, skip = (np.frombuffer(b, d).reshape(t, h // 16, w // 16) for b, d in zip(signals, (np.int32, np.int32, np.uint8)))
    coded = skip == 0                                   # a skipped block counts as no motion and no residual
    groups = frame_groups(t)
    n = TOKEN // 16
    motion = np.maximum.reduceat((motion * coded).reshape(t, h // TOKEN, n, w // TOKEN, n).max((2, 4)), groups)
    res = np.maximum.reduceat((res * coded).reshape(t, h // TOKEN, n, w // TOKEN, n).sum((2, 4)), groups)
    return np.sqrt(motion.astype(np.float32)), res.astype(np.float32) / np.float32(TOKEN * TOKEN)


def _threshold(motion, res, cfg, h, w):
    motion_px, residual = cfg["motion_px"], cfg["residual"]
    s0 = cfg["residual_short_side"]
    if s0 is not None:
        residual *= (s0 / max(s0, min(h, w))) ** 0.5
    return (motion >= np.float32(motion_px * (h * w / (480 * 640)) ** 0.5)) | (res > np.float32(residual))


def _rank(x: torch.Tensor):
    """Percentile rank in [0, 1], ties at their mean rank; all zero when the values do not vary."""
    vals = x.reshape(-1).float()
    if vals.numel() <= 1 or bool(vals.max() == vals.min()):
        return torch.zeros_like(x, dtype=torch.float32)
    sorted_vals, order = torch.sort(vals)
    _, counts = torch.unique_consecutive(sorted_vals, return_counts=True)
    mean_rank = torch.repeat_interleave(torch.cumsum(counts, 0) - counts + (counts - 1) / 2.0, counts)
    ranks = torch.empty_like(mean_rank)
    ranks[order] = mean_rank
    return (ranks / (vals.numel() - 1)).reshape(x.shape)


def _priority_drop(motion, res, drop: float):
    """Exactly `drop` of the video's tokens go, the lowest r * (1 + LAM * m) first (r, m: percentile ranks of residual and motion); equal scores: the later token goes first."""
    score = _rank(res) * (1.0 + LAM * _rank(motion))
    keep = torch.zeros(score.numel(), dtype=torch.bool)
    keep[torch.argsort(score.reshape(-1), descending=True, stable=True)[:max(1, round((1.0 - drop) * score.numel()))]] = True
    return keep.reshape(score.shape)


def keep_mask(rgb: np.ndarray, kind: str, drop: float = 0.7) -> torch.Tensor:
    """uint8 RGB frames [T, H, W, 3] (H and W multiples of 32; one frame for a picture) -> bool [T', H / 32, W / 32], True = the token stays.

    kind "image": the threshold decision of one intra frame. kind "video": a video drops at least `drop` of its tokens (the threshold
    decision when it already drops more). At least one token always stays."""
    t, h, w, _ = rgb.shape
    if h % TOKEN or w % TOKEN:
        raise ValueError(f"a reference of {w}x{h} pixels is not a multiple of {TOKEN}")
    cfg = SETTINGS[kind]
    motion, res = _signals(rgb, cfg)
    floor = _threshold(motion, res, cfg, h, w)
    keep = torch.from_numpy(floor)
    if kind == "video" and 0.0 < drop < 1.0 and not 1.0 - float(floor.mean()) >= drop:
        keep = _priority_drop(torch.from_numpy(motion), torch.from_numpy(res), drop)
    if not keep.any():
        keep.view(-1)[0] = True
    return keep


def to_rgb24(frames: torch.Tensor) -> np.ndarray:
    """Frames [N, H, W, 3] in 0..1 -> uint8 [N, H, W, 3], rounded once."""
    return frames.clamp(0, 1).mul(255.0).round().to(torch.uint8).cpu().numpy()
