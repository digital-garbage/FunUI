"""Codec pruning: asks the model to leave out the reference tokens a video codec finds static or flat."""

from . import prune


def unavailable():
    if not prune.available():
        return "the video library of this backend (PyAV) cannot write x264"
    return None


def prepare(run) -> None:
    drop, pictures = float(run.settings.get("clip_drop", 0.7)), bool(run.settings.get("pictures", True))
    run.values["ref_prune"] = {"start": lambda blocks: start(blocks, drop, pictures)}


def start(blocks, drop: float, pictures: bool) -> None:
    """Begin the masks of the reference blocks on the CPU, one thread each, while the card encodes the same references. A block's "keep" becomes
    a future of its mask (bool [token frames, rows, columns]); the encoder takes it when the block's latent is done. Sound is left alone."""
    from concurrent.futures import ThreadPoolExecutor
    work = [b for b in blocks if b["kind"] == "video" or b["kind"] == "image" and pictures]
    if not work:
        return
    pool = ThreadPoolExecutor(len(work), thread_name_prefix="funui-codec")
    for b in work:
        b["keep"] = pool.submit(prune.keep_mask, prune.as_bytes(b["frames"]), b["kind"] == "video", drop)
    pool.shutdown(wait=False)
