import types

import torch

from engine.modules.cut_opening import server


def test_a_streamed_opening_cut_reaches_into_the_next_chunk():
    kept, state, notes = streamed(20)
    assert kept == [(0, 0), (14, 14000), (17, 17000)] and state["cut_left"] == 0           # nothing of the cut stretch is left over
    assert notes[-1].startswith("cut 20 frames")


def test_a_cut_longer_than_the_clip_leaves_its_last_frame():
    kept, state, notes = streamed(90)
    assert kept == [(0, 0), (0, 0), (1, 1000)]


def streamed(frames):
    state, kept, notes = {}, [], []
    for i in range(3):
        v = {"pictures": torch.zeros(17, 2, 2, 3), "sound": torch.zeros(2, 17 * 1000), "fps": 24, "sample_rate": 24000, "chunk": i, "last": i == 2, "stream": state}
        server.post(types.SimpleNamespace(settings={"frames": frames}, values=v, note=notes.append))
        kept.append((int(v["pictures"].shape[0]), int(v["sound"].shape[-1])))
    return kept, state, notes
