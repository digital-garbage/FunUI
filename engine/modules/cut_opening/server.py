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


def sample(run) -> None:
    wanted = int(run.settings.get("frames", 0))
    v = run.values
    pictures, sound, cut = cut_opening(v["pictures"], v.get("sound"), v["fps"], v.get("sample_rate", 0), wanted)
    if cut == 0:
        run.note("nothing cut")
        return
    v["pictures"], v["sound"] = pictures, sound
    note = f"cut {cut} of {cut + int(pictures.shape[0])} frames ({cut / v['fps']:.2f}s)"
    if wanted > cut:
        note += f"; asked for {wanted}, but one frame has to stay"
    run.note(note)
