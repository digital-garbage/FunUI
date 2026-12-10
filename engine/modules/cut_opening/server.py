"""Cut the opening on the decoded clip: frames off the front, and the sound by the same time."""


def cut_opening(pictures, sound, fps, rate, frames):
    """-> (pictures, sound, how many frames were cut). Never an empty clip: one frame always stays."""
    total = int(pictures.shape[0])
    cut = max(0, min(int(frames), total - 1))
    if cut == 0:
        return pictures, sound, 0
    if sound is not None:
        samples = min(int(round(cut / float(fps) * int(rate))), int(sound.shape[-1]))
        sound = sound[..., samples:]
    return pictures[cut:], sound, cut


def post(run) -> None:
    wanted = int(run.settings.get("frames", 0))
    v = run.values
    state = v.get("stream")
    if state is not None:                             # a streamed run: the opening may reach past the first chunk
        left = state.setdefault("cut_left", wanted)
        if left <= 0:
            return
        total = int(v["pictures"].shape[0])
        cut = min(left, total if v.get("chunk", 0) > 0 else total - 1)       # the clip keeps its first chunk's last frame at least
        if cut:
            pictures, sound, cut = cut_opening(v["pictures"], v.get("sound"), v["fps"], v.get("sample_rate", 0), cut) if cut < total else \
                (v["pictures"][:0], None if v.get("sound") is None else v["sound"][..., :0], total)
            v["pictures"], v["sound"] = pictures, sound
        state["cut_left"] = left - cut
        if state["cut_left"] == 0 or v.get("chunk", 0) == 0:
            run.note(f"cut {wanted - state['cut_left']} frames from the opening ({(wanted - state['cut_left']) / v['fps']:.2f}s)")
        return
    pictures, sound, cut = cut_opening(v["pictures"], v.get("sound"), v["fps"], v.get("sample_rate", 0), wanted)
    if cut == 0:
        run.note("nothing cut")
        return
    v["pictures"], v["sound"] = pictures, sound
    note = f"cut {cut} of {cut + int(pictures.shape[0])} frames ({cut / v['fps']:.2f}s)"
    if wanted > cut:
        note += f"; asked for {wanted}, but one frame has to stay"
    run.note(note)
