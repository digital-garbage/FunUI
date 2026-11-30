"""Frame generation with a stand-in for nvidia-vfx: frame order, count, rate, 10-bit round trip, and the refusals."""

import sys
import types

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from engine.modules.framegen import server


class FakeFG:
    """Returns the average of the two frames (any encoding), as a dlpack-able image."""
    class Mode:
        LOW, MEDIUM, HIGH = "LOW", "MEDIUM", "HIGH"

    class ImageEncoding:
        RGB10A2 = "RGB10A2"
    loads = 0

    def __init__(self, mode, **kw):
        self.mode, self.kw = mode, kw

    def load(self):
        FakeFG.loads += 1

    def run(self, a, b, frame_index):
        t = frame_index / self.frame_multiplier
        if a.dtype == torch.uint32:
            img = server.pack10(server.unpack10(a) * (1 - t) + server.unpack10(b) * t)
        else:
            img = a * (1 - t) + b * t
        return types.SimpleNamespace(image=img)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvvfx", types.SimpleNamespace(VideoFrameGeneration=FakeFG))
    server._held.clear()
    FakeFG.loads = 0
    return FakeFG


def test_in_between_frames_go_between_their_pair_in_order(fake):
    x = torch.stack([torch.full((4, 6, 3), v) for v in (0.0, 0.3, 0.9)])
    out = server.interpolate(x, server.options({"multiplier": "3"}), device="cpu")
    want = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    assert out.shape == (7, 4, 6, 3)
    assert torch.allclose(out[:, 0, 0, 0], torch.tensor(want), atol=1e-6)
    assert fake.loads == 1                                   # one load for the whole clip


def test_ten_bit_frames_round_trip_within_one_step(fake):
    x = torch.rand(2, 4, 4, 3)
    out = server.interpolate(x, server.options({"tenbit": True}), device="cpu")
    assert out.shape[0] == 3 and torch.allclose(out[1], (x[0] + x[1]) / 2, atol=2 / 1023)


def ctx(device):
    return types.SimpleNamespace(device=torch.device(device), check_cancel=lambda: None)


def test_post_raises_the_rate_and_notes_it(fake, monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "interpolate", lambda p, o, d, c: (seen.update(o) or torch.zeros(5, 2, 2, 3)))
    values = {"pictures": torch.zeros(3, 2, 2, 3), "fps": 24}
    run = ModuleRun("framegen", {"enabled": True, "multiplier": "2"}, RunHooks(), ctx("cuda"), values=values)
    server.post(run)
    assert values["fps"] == 48 and values["pictures"].shape[0] == 5 and seen["mode"] == "MEDIUM"
    assert "3 frames at 24 fps became 5 at 48 fps" in run.notes[0]


def test_refuses_without_the_add_on_or_a_card(fake, monkeypatch):
    values = {"pictures": torch.zeros(3, 2, 2, 3), "fps": 24}
    with pytest.raises(ValueError, match="needs an NVIDIA card"):
        server.post(ModuleRun("framegen", {"enabled": True}, RunHooks(), ctx("cpu"), values=values))
    monkeypatch.setitem(sys.modules, "nvvfx", None)
    assert "not installed" in server.unavailable()
    with pytest.raises(ValueError, match="cannot run on this server"):
        server.post(ModuleRun("framegen", {"enabled": True}, RunHooks(), ctx("cuda"), values=values))


def test_the_server_leaves_out_a_module_it_cannot_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvvfx", None)
    from backend import modules
    found = modules.feature_modules()
    assert "framegen" not in found and "nvidia-vfx" in modules.UNAVAILABLE["framegen"]
    assert "sharpness" in found
