"""What a clip file says about itself, read the same way by the app and the backend. Blocking; needs PyAV."""

from __future__ import annotations


def rate_of(stream) -> float:
    return float(stream.average_rate or stream.guessed_rate or 24.0)


def count_frames(box, stream) -> int:
    """How many pictures the video stream holds: what the file says, or its length in seconds (webm and mkv keep it for the whole file,
    not for the stream), or the packets counted one by one. Reads the file from the start when it must count, and goes back there."""
    import av
    if stream.frames:
        return int(stream.frames)
    if stream.duration and stream.time_base:
        return round(float(stream.duration * stream.time_base) * rate_of(stream))
    if box.duration and len(box.streams) == 1:              # with sound beside it the file lasts as long as the longer of the two
        return round(box.duration / av.time_base * rate_of(stream))
    total = sum(1 for packet in box.demux(stream) if packet.size)
    box.seek(0)
    return total
