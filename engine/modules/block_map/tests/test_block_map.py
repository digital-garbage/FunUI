"""Block map on a tiny H3 denoiser: a profile run saves a map, later runs follow it, and the switch and routes behave."""

import asyncio

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from backend import datadir
from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from engine.models.h3 import dit
from engine.models.h3 import sampling as S
from engine.models.h3.server import H3
from engine.models.h3.text_encoder import H3Conditioning
from engine.models.h3.tests.test_training_step import TINY, randomize
from engine.modules.block_map import measure, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FUNUI_DATA", str(tmp_path))


def tiny_h3(blocks=6):
    net = dit.MiniMaxH3Model(**{**TINY, "num_layers": blocks}, dtype=torch.float32)
    randomize(net)
    net.requires_grad_(False).eval()
    model = H3.__new__(H3)
    model.denoiser = net
    model.sampling = S.ModelSamplingAV(shift=net.sigma_shift_video, audio_shift=net.sigma_shift_audio)
    return model


@pytest.fixture
def mine(tmp_path, monkeypatch):
    """This computer's side: the folder the maps and the switch are kept in."""
    from engine.modules.block_map import client
    monkeypatch.setattr(client, "folder", lambda: tmp_path / "mine" / "block_map")
    return client


def sample_once(model, steps=5, learned=None, **settings):
    hooks = RunHooks()
    run = ModuleRun("block_map", settings, hooks, None, model=model, learned=learned or {}, captures={})
    server.sample(run)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    sigmas = torch.linspace(1.0, 0.0, steps + 1)
    hooks.state.steps = steps
    video, audio = model.denoise(cond, shapes, 3, sigmas, steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                                 wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return hooks, run, video


def hand_back(mine, run):
    from client import learning
    mine.received("job", {name: learning.decode_array(entry) for name, entry in (run.captures.get("block_map") or {}).items()})


def test_with_no_map_and_the_switch_off_a_run_is_unchanged(mine):
    model = tiny_h3()
    plain = sample_once(model, follow=False)[2]
    hooks, run, video = sample_once(model, learned=mine.prepare(None)[0])
    assert torch.equal(plain, video) and hooks.state.block_map is None and not mine.enabled()


def test_a_profile_run_hands_back_a_map_that_is_saved_here_and_the_next_run_follows_it(mine):
    model = tiny_h3(blocks=6)
    mine.set_enabled(True)
    plain = sample_once(model, follow=False)[2]
    hooks, run, video = sample_once(model, steps=6, learned=mine.prepare(None)[0])
    assert mine.maps() == {}, "the backend writes nothing: the map is handed back"
    hand_back(mine, run)
    assert not mine.enabled(), "one profile per switch"
    assert torch.equal(video, plain) or video.shape == plain.shape
    data = mine.load(6)
    assert data and data["blocks"] == 6 and data["groups"] == [[0, 5], [5, 6]] and set(data) >= {"attention", "residual", "points"}
    assert all(c is not None for row in data["attention"]["leverage"] for c in row)
    assert not hooks.state.probing
    hooks2, run2, video2 = sample_once(model, learned=mine.prepare(None)[0])
    assert any("following the saved map" in n for n in run2.notes)
    view = hooks2.state.block_map
    assert view is not None
    m = view.multipliers("attention", 0.5, range(6))
    assert abs(sum(m.values()) / 6 - 1.0) < 0.02 or view.flat("attention")
    assert torch.equal(video2, plain), "following the map changes nothing by itself: a feature reads it"


def test_a_profile_never_changes_the_picture_of_the_run_it_rides_on(mine):
    model = tiny_h3(blocks=6)
    plain = sample_once(model, follow=False)[2]
    mine.set_enabled(True)
    assert torch.allclose(sample_once(model, learned=mine.prepare(None)[0])[2], plain, atol=1e-6)


def test_the_screens_switch_status_clear_and_export_are_answered_here(mine):
    from client import blockmap_routes
    async def go():
        app = web.Application()
        table = web.RouteTableDef()
        blockmap_routes.register(table, "")
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            assert (await (await c.get("/api/m/block_map/status")).json())["enabled"] is False
            assert (await (await c.post("/api/m/block_map/enabled", json={"enabled": True})).json())["enabled"] is True
            assert mine.enabled()
            mine.folder().mkdir(parents=True)
            (mine.folder() / "6_blocks.json").write_text('{"blocks": 6, "groups": [[0, 5], [5, 6]], "points": [0.1, 0.45, 0.8]}')
            assert (await (await c.get("/api/m/block_map/status")).json())["maps"] == ["6_blocks.json"]
            assert (await c.get("/api/m/block_map/export/6")).status == 200 and (await c.get("/api/m/block_map/export/7")).status == 404
            assert (await (await c.post("/api/m/block_map/clear", json={})).json())["maps"] == []
    asyncio.run(go())
