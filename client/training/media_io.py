"""What the pickers show beside a clip. Blocking."""

from __future__ import annotations


def clip_info(path) -> dict | None:
    """{"frames", "fps"} of a video file at its own rate, or None when it cannot be read."""
    try:
        import av

        from shared import clips
        with av.open(str(path)) as box:
            s = box.streams.video[0]
            src, total = clips.rate_of(s), clips.count_frames(box, s)
    except Exception:                                     # noqa: BLE001 -- an unreadable file is just left without a number
        return None
    return {"frames": total, "fps": round(src, 3)} if total else None
