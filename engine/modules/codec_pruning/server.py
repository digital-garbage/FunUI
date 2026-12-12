"""Codec pruning: asks the model to leave out the reference tokens a video codec finds static or flat."""

from core import addons

from . import prune


def unavailable():
    if not addons.enabled("codec_pruning"):
        return "it needs the Codec pruning add-on (open it in Settings, Models & Pipeline and press Install)"
    if not prune.available():
        return "the codec reader of its add-on does not load here"
    return None


def prepare(run) -> None:
    drop, pictures = float(run.settings.get("clip_drop", 0.7)), bool(run.settings.get("pictures", True))
    run.values["ref_prune"] = {"start": lambda blocks: start(blocks, drop, pictures)}


def start(blocks, drop: float, pictures: bool) -> None:
    """Begin the masks of the reference blocks on the CPU, one thread each, while the card encodes the same references. A block's "keep" becomes
    a future of its mask (bool [token frames, rows, columns]); the encoder takes it when the block's latent is done. Sound is left alone."""
    from concurrent.futures import ThreadPoolExecutor
    work = [(b, "image" if b["kind"] == "image" else "video") for b in blocks if b["kind"] in ("image", "video") and (pictures or b["kind"] != "image")]
    if not work:
        return
    pool = ThreadPoolExecutor(len(work), thread_name_prefix="funui-codec")
    for b, kind in work:
        b["keep"] = pool.submit(prune.keep_mask, prune.to_rgb24(b["frames"]), kind, drop)
    pool.shutdown(wait=False)
