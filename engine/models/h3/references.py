"""Reference pictures, clips and sound for MiniMax H3 (the "<Picture i> / <Video k> / <Audio j>" tags of the prompt).

Same rules as ComfyUI's MiniMaxH3ReferenceToVideo: images, then videos (each soundtrack's label right before its
video), then standalone sound. Sizes go to multiples of 32, the latent grid is size // 16, reference clips are cut
to 17k + 5 frames and the text encoder sees a clip at 2 frames a second.
"""

import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

import torch

CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
REF_IMAGE_SHORT_EDGE = 2048
FPS = 24
AUDIO_RATE = 32000
MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS = 9, 3, 3
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


def kind_of(path, default="image"):
    """image, video or audio, by the file's name (`default` when the name says nothing)."""
    suffix = Path(str(path)).suffix.lower()
    return "video" if suffix in VIDEO_SUFFIXES else "audio" if suffix in AUDIO_SUFFIXES else "image" if suffix in IMAGE_SUFFIXES else default


def sniff(path) -> str:
    """image, video or audio, by what the file holds (the store keeps files under their hash, with no suffix)."""
    try:
        from PIL import Image
        with Image.open(path):
            return "image"
    except Exception:                                      # noqa: BLE001 -- not a picture
        pass
    probe = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True)
    kinds = probe.stdout.split()
    return "video" if "video" in kinds else "audio" if "audio" in kinds else "image"


def adapt_canvas(width: int, height: int):
    """768 short edge, 768 * 1344 area at most, each side to a multiple of 32."""
    ratio = width / height
    nom_w, nom_h = (BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE) if ratio >= 1.0 else (BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio)
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def resize(frames: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """[N, H, W, C] 0..1 -> [N, height, width, 3], Lanczos through 8 bits as ComfyUI does; an image already that size is left alone."""
    frames = frames[..., :3]
    if (frames.shape[2], frames.shape[1]) == (width, height):
        return frames
    import numpy as np
    from PIL import Image
    out = []
    for f in frames:
        im = Image.fromarray((f.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy())
        out.append(torch.from_numpy(np.asarray(im.resize((width, height), Image.LANCZOS), dtype=np.float32) / 255.0))
    return torch.stack(out)


def image_size(w: int, h: int, width: int, height: int, mode: str):
    """The size a reference picture is used at: 'match' keeps the generation's pixel area (down only), 'max' a 2048 short edge."""
    scale = min(1.0, math.sqrt((width * height) / (w * h))) if mode == "match" else min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
    return (max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise ValueError("Reading a reference clip or sound needs ffmpeg, which this server does not have.")
    return path


def load_audio(path) -> Optional[torch.Tensor]:
    """The file's sound as [1, 2, L] stereo at 32 kHz in -1..1, or None when it has none."""
    run = subprocess.run([_ffmpeg(), "-loglevel", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(AUDIO_RATE), "-f", "f32le", "-"],
                         capture_output=True)
    if run.returncode != 0 or not run.stdout:
        return None
    wave = torch.frombuffer(bytearray(run.stdout), dtype=torch.float32).reshape(-1, 2)
    return wave.T.unsqueeze(0).contiguous()


def clip_size(w: int, h: int):
    """The size a reference clip is used at: the model's canvas for its shape, never larger than the clip itself."""
    cw, ch = adapt_canvas(w, h)
    if w * h < cw * ch:
        cw, ch = max(CANVAS_MULTIPLE, round(w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE), max(CANVAS_MULTIPLE, round(h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return cw, ch


def load_video(path, max_frames: int, fit=None) -> torch.Tensor:
    """The clip at 24 frames a second as [N, H, W, 3] in 0..1, at most `max_frames` frames. `fit(width, height)` gives the size to bring each
    frame to while the clip is read, so a large clip never lies in memory at its full size."""
    probe = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)], capture_output=True, text=True)
    try:
        import json
        stream = json.loads(probe.stdout)["streams"][0]
        w, h = int(stream["width"]), int(stream["height"])
        turned = any(abs(int(float(d.get("rotation", 0)))) % 180 == 90 for d in stream.get("side_data_list") or [])
        if turned:
            w, h = h, w                                    # ffmpeg turns a rotated clip upright; the frames come out at the turned size
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError(f"{Path(str(path)).name} has no picture that can be read.")
    import tempfile
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from PIL import Image
    size = fit(w, h) if fit else (w, h)

    def frame(raw):
        im = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        return im if size == (w, h) else np.asarray(Image.fromarray(im).resize(size, Image.LANCZOS))
    workers = max(1, min(8, os.cpu_count() or 1))
    out, waiting = [], deque()
    with tempfile.TemporaryFile() as said, ThreadPoolExecutor(workers, thread_name_prefix="funui-clip") as pool:
        run = subprocess.Popen([_ffmpeg(), "-loglevel", "error", "-i", str(path), "-an", "-vf", f"fps={FPS}", "-frames:v", str(int(max_frames)),
                                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=said)
        try:
            while len(raw := run.stdout.read(w * h * 3)) == w * h * 3:
                waiting.append(pool.submit(frame, raw))
                if len(waiting) > 2 * workers:                       # a few frames at full size at a time, not the whole clip
                    out.append(waiting.popleft().result())
            out += [f.result() for f in waiting]
            run.stdout.close()
            code = run.wait()
        finally:
            if run.poll() is None:
                run.kill()
                run.wait()
    if code != 0 or not out:
        raise ValueError(f"{Path(str(path)).name} could not be read as a video.")
    frames = torch.empty(len(out), size[1], size[0], 3)
    for i, im in enumerate(out):
        frames[i] = torch.from_numpy(im.copy())
        out[i] = None
    return frames.div_(255.0)


def plan(items, frame_count: int, width: int, height: int, mode: str = "match", load=None) -> dict:
    """What the references need, before any model runs.

    items: [{"path", "name"}] in the order the job lists them (the kind comes from the name; the store's own file names carry none). Returns
    {"items": the text encoder's presentation, "blocks": [(kind, data)] to encode, in the same order}.
    """
    images, videos, audios = [], [], []
    for it in items:
        {"image": images, "video": videos, "audio": audios}[kind_of(it.get("name") or "", None) or sniff(it["path"])].append(it)
    if len(images) > MAX_IMAGES or len(videos) > MAX_VIDEOS or len(audios) > MAX_AUDIOS:
        raise ValueError(f"A reference list holds at most {MAX_IMAGES} pictures, {MAX_VIDEOS} clips and {MAX_AUDIOS} sounds.")
    presented, blocks = [], []
    from backend import pictures
    for it in images:
        pic = pictures.load(it["path"])
        tw, th = image_size(pic.shape[2], pic.shape[1], width, height, mode)
        resized = resize(pic[:1], tw, th)
        presented.append({"type": "image", "data": resized})
        blocks.append({"kind": "image", "frames": resized, "latent_h": th // 16, "latent_w": tw // 16})
    for it in videos:
        frames = load(it["path"], frame_count) if load else load_video(it["path"], frame_count, clip_size)
        cw, ch = clip_size(frames.shape[2], frames.shape[1]) if load else (frames.shape[2], frames.shape[1])
        frames = resize(frames, cw, ch)[:frame_count]
        n = frames.shape[0]
        if n < 5:
            raise ValueError("A reference clip needs at least 5 frames (about 0.2 s at 24 fps).")
        while n % 17 != 5:
            n -= 1
        frames = frames[:n]
        sound = load_audio(it["path"])
        if sound is not None:
            sound = sound[..., :int(round(n * AUDIO_RATE / FPS))]          # the soundtrack covers the same stretch as the frames kept
            presented.append({"type": "audio"})
        every = FPS // 2
        pick = list(range(0, n, every))
        presented.append({"type": "video", "data": frames[pick], "timestamps": [i / 2.0 for i in range(len(pick))]})
        blocks.append({"kind": "video", "frames": frames, "latent_h": ch // 16, "latent_w": cw // 16, "sound": sound})
    for it in audios:
        sound = load_audio(it["path"])
        if sound is None:
            raise ValueError(f"{Path(str(it['path'])).name} has no sound that can be read.")
        presented.append({"type": "audio"})
        blocks.append({"kind": "audio", "sound": sound})
    return {"items": presented, "blocks": blocks}


def shrink_blocks(blocks, ratio: float):
    """The picture blocks of a plan at `ratio` of their size per side (to the canvas multiple), for a first stage on a smaller picture; clips and sounds
    are left out. -> [block] in the same order as the pictures."""
    out = []
    for b in blocks:
        if b["kind"] != "image":
            continue
        h, w = b["frames"].shape[1], b["frames"].shape[2]
        nw, nh = (max(CANVAS_MULTIPLE, round(w * ratio / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
                  max(CANVAS_MULTIPLE, round(h * ratio / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
        out.append({"kind": "image", "frames": resize(b["frames"], nw, nh), "latent_h": nh // 16, "latent_w": nw // 16})
    return out


def _mask(block, z):
    """The block's codec-pruning mask (a finished mask or a future of one) as bool [token frames, rows, columns], checked against the latent `z`; None when it has none."""
    keep = block.get("keep")
    if keep is None:
        return None
    if hasattr(keep, "result"):
        keep = keep.result()
    if keep is None:
        return None
    want = (z.shape[2], z.shape[3] // 2, z.shape[4] // 2)
    if tuple(keep.shape) != want:
        raise ValueError(f"the codec pruning mask of a reference is {tuple(keep.shape)} tokens, its latent is {want}")
    return keep


def encode_blocks(blocks, encode_video, encode_audio) -> List[dict]:
    """The DiT's reference blocks. encode_video([N,H,W,3]) -> latent [1,24,T,h,w]; encode_audio([1,2,L]) -> latent [1,32,2,T]; either may be None.
    A block with a "keep" (a codec pruning mask, or a future of one) gives its block the same "keep"."""
    out = []
    for b in blocks:
        if b["kind"] == "image":
            if encode_video is not None:
                z = encode_video(b["frames"])
                made = {"kind": "image", "latent_h": b["latent_h"], "latent_w": b["latent_w"], "latent": z}
                if _mask(b, z) is not None:
                    made["keep"] = _mask(b, z)
                out.append(made)
        elif b["kind"] == "video":
            if encode_video is None:
                continue
            z = encode_video(b["frames"])
            audio, rt = None, 0
            if b.get("sound") is not None and encode_audio is not None:
                audio = encode_audio(b["sound"])
                rt = audio.shape[-1]
            made = {"kind": "video_audio" if rt else "video", "latent_t": z.shape[2], "latent_h": b["latent_h"], "latent_w": b["latent_w"],
                    "ref_audio_t": rt, "latent": z, "audio_latent": audio}
            if _mask(b, z) is not None:
                made["keep"] = _mask(b, z)
            out.append(made)
        elif encode_audio is not None:
            audio = encode_audio(b["sound"])
            out.append({"kind": "audio", "ref_audio_t": audio.shape[-1], "audio_latent": audio})
    return out
