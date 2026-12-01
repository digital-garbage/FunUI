import torch

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.dynashift import server


def test_the_schedule_is_bent_and_stays_descending_with_both_ends_kept():
    base = torch.linspace(1.0, 0.0, 9)
    hooks = RunHooks()
    server.sample(ModuleRun("dynashift", {"start": 3.0, "end": 1.0}, hooks, None))
    out = hooks.schedule(base)
    assert out[0] == 1.0 and out[-1] == 0.0 and len(out) == len(base)
    assert (out[1:] < out[:-1]).all() and (out[1:-1] > base[1:-1]).all()      # a shift above 1 keeps more noise


def test_shift_one_changes_nothing_and_long_runs_fade_out():
    base = torch.linspace(1.0, 0.0, 41)
    assert torch.allclose(server.shifted(base, 1.0, 1.0), base, atol=1e-6)
    full = server.shifted(torch.linspace(1.0, 0.0, 9), 3.0, 3.0, adapt=True) - torch.linspace(1.0, 0.0, 9)
    long = server.shifted(base, 3.0, 3.0, adapt=True) - base
    assert full.abs().max() > long.abs().max()
