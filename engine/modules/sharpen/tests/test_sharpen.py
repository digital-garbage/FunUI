import torch

from engine.modules.sharpen import server


def test_the_kernel_keeps_flat_areas_and_boosts_edges():
    flat = torch.ones(1, 4, 16, 16) * 0.7
    assert torch.allclose(server.unsharp(flat, 5, 0.4), flat, atol=1e-5)
    edge = torch.zeros(1, 4, 16, 16)
    edge[..., 8:] = 1.0
    out = server.unsharp(edge, 3, 0.2)
    assert out.max() > 1.0 and out.min() < 0.0               # overshoot at the edge: that is the sharpening
    assert torch.allclose(out[..., :2], edge[..., :2], atol=1e-4)


def test_softening_goes_the_other_way_and_zero_adds_nothing():
    class Run:
        settings = {"amount": -0.4, "radius": 3}
        notes = []

        def __init__(self):
            self.added = []
            self.hooks = type("H", (), {"add": lambda s, point, fn: self.added.append((point, fn))})()

        def note(self, t):
            self.notes.append(t)
    run = Run()
    server.sample(run)
    point, fn = run.added[0]
    c, u = torch.randn(1, 4, 16, 16), torch.randn(1, 4, 16, 16)
    sharp = server.unsharp(c - u, 3, 0.4) + u
    assert point == "guidance" and torch.allclose(fn(c, u, 1.0), u + (2 * c - sharp - u))
    run.settings = {"amount": 0.0}
    run.added.clear()
    server.sample(run)
    assert not run.added


def test_a_spread_wider_than_the_picture_still_works():
    import torch
    from engine.modules.sharpen.server import unsharp
    x = torch.rand(1, 4, 8, 12)
    assert unsharp(x, 31, 0.4).shape == x.shape


def test_the_sd15_network_takes_every_size_the_screens_offer(monkeypatch):
    import torch
    from engine.models.sd15 import unet
    monkeypatch.setattr(unet, "CH", 32)
    monkeypatch.setattr(unet, "TIME", 64)
    net = unet.UNet().eval()
    for h, w in ((8, 8), (12, 20), (9, 15)):              # 64x64, 96x160, 72x120 pixels
        with torch.no_grad():
            assert net(torch.rand(1, 4, h, w), torch.tensor([10.0]), torch.rand(1, 3, 768)).shape == (1, 4, h, w)
