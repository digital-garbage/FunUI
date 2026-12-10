import types

import torch

from engine.modules.cut_opening import server


def test_a_streamed_opening_cut_reaches_into_the_next_chunk():
    state, kept, notes = {}, [], []
    for i in range(3):
        v = {"pictures": torch.zeros(17, 2, 2, 3), "sound": torch.zeros(2, 17 * 1000), "fps": 24, "sample_rate": 24000, "chunk": i, "stream": state}
        server.post(types.SimpleNamespace(settings={"frames": 20}, values=v, note=notes.append))
        kept.append((int(v["pictures"].shape[0]), int(v["sound"].shape[-1])))
    assert kept == [(1, 1000), (13, 13000), (17, 17000)] and state["cut_left"] == 0
    assert notes[-1].startswith("cut 20 frames")
