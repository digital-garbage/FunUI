"""Codec pruning: asks the model to leave out the reference tokens a video codec finds static or flat."""

from . import prune


def unavailable():
    if not prune.available():
        return "the video library of this backend (PyAV) cannot write x264 or read its motion vectors"
    return None


def prepare(run) -> None:
    drop, pictures = float(run.settings.get("clip_drop", 0.7)), bool(run.settings.get("pictures", True))
    said = set()

    def note(text):                                      # a run may hand over its references twice, the second time smaller
        if text not in said:
            said.add(text)
            run.note(text)
    run.values["ref_prune"] = {"start": lambda blocks: start(blocks, drop, pictures, note)}


def _mask(frames, clip: bool, drop: float, note):
    """The mask of one reference. One that cannot be made costs the pruning of that reference, not the run."""
    try:
        return prune.keep_mask(prune.as_bytes(frames), clip, drop)
    except Exception as exc:  # noqa: BLE001
        note(f"a reference {'clip' if clip else 'picture'} is used whole, because the video codec could not read it ({type(exc).__name__}: {str(exc)[:200]})")
        return None


def start(blocks, drop: float, pictures: bool, note=lambda text: None) -> None:
    """Begin the masks of the reference blocks on the CPU, one thread each, while the card encodes the same references. A block's "keep" becomes
    a future of its mask (bool [token frames, rows, columns], or None to keep it whole); the encoder takes it when the block's latent is done. Sound is left alone."""
    from concurrent.futures import ThreadPoolExecutor
    work = [b for b in blocks if b["kind"] == "video" or b["kind"] == "image" and pictures]
    if not work:
        note("nothing to leave out: " + ("the references are pictures, and Prune pictures too is off" if any(b["kind"] == "image" for b in blocks)
                                         else "this scene has no reference picture or clip"))
        return
    pool = ThreadPoolExecutor(len(work), thread_name_prefix="funui-codec")
    for b in work:
        b["keep"] = pool.submit(_mask, b["frames"], b["kind"] == "video", drop, note)
    pool.shutdown(wait=False)
