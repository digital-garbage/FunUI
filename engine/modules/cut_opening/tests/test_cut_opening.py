import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.cut_opening import server


def values(frames=12):
    return {"pictures": torch.arange(frames, dtype=torch.float32).reshape(frames, 1, 1, 1).expand(frames, 2, 2, 3).clone(),
            "fps": 24, "sound": torch.arange(48000, dtype=torch.float32).reshape(1, -1), "sample_rate": 48000}


def test_frames_and_the_matching_sound_come_off_the_front():
    v = values()
    run = ModuleRun("cut_opening", {"frames": 6}, RunHooks(), None, values=v)
    server.sample(run)
    assert v["pictures"].shape[0] == 6 and float(v["pictures"][0, 0, 0, 0]) == 6.0
    assert v["sound"].shape[-1] == 48000 - 12000 and "cut 6 of 12" in run.notes[0]


def test_one_frame_always_stays_and_zero_cuts_nothing():
    v = values(5)
    run = ModuleRun("cut_opening", {"frames": 99}, RunHooks(), None, values=v)
    server.sample(run)
    assert v["pictures"].shape[0] == 1 and "one frame has to stay" in run.notes[0]
    v = values()
    server.sample(ModuleRun("cut_opening", {"frames": 0}, RunHooks(), None, values=v))
    assert v["pictures"].shape[0] == 12
