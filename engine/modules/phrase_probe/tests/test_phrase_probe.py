import asyncio

import numpy as np
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import learning, phrase_routes, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.phrase_probe import client as part, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def run_once(placed, record=True, steps=3):
    model = tiny_h3(blocks=3)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks, caps, calls = RunHooks(), {}, []
    run = ModuleRun("phrase_probe", {}, hooks, None, model=model, learned={"record": record}, captures=caps, values={"placed": placed})
    server.sample(run)
    hooks.add("model_call", lambda call, x, s, *r: (calls.append(hooks.state.probing), call(x, s, *r))[1])
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return out[0], caps.get("phrase_probe"), calls, run


def test_the_probe_changes_no_picture_and_costs_one_pass_per_phrase_per_call():
    placed = {"base": 1, "length": 4, "spans": [(0, 2, 1.5), (2, 3, 1.5)]}
    plain, none, calls0, _ = run_once(placed, record=False)
    assert none is None and calls0 == [False] * 3
    seen, caps, calls, run = run_once(placed)
    assert torch.equal(plain, seen)
    assert calls.count(False) == 3 and calls.count(True) == 3 * 2
    maps = learning.decode_array(caps["map"])
    assert maps.shape == (2, 2, 3) and np.isfinite(maps).all()


def test_no_phrase_means_no_measurement_and_the_client_keeps_the_latest_result():
    _, caps, calls, run = run_once(None)
    assert caps is None and "no phrases" in run.notes[0]
    _, caps, _, _ = run_once({"base": 1, "length": 4, "spans": [(0, 2, 1.5)]})
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("phrase_probe", {}, None))
    part.set_enabled(True)
    assert part.prepare(learning.PrepareRun("phrase_probe", {}, None))[0] == {"record": True}
    part.received("job", {n: learning.decode_array(e) for n, e in caps.items()})
    res = part.latest()
    assert res["phrases"][0]["tokens"] == 2 and len(res["phrases"][0]["read"]) == 3 and part.peaks(res)[0]["read_top"]


def test_the_routes_answer_status_enabled_clear_and_export():
    async def go():
        table = web.RouteTableDef()
        phrase_routes.register(table, "")
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            st = await (await c.get("/api/m/phrase_probe/status")).json()
            assert st["enabled"] is False and st["latest"] is None
            assert (await (await c.post("/api/m/phrase_probe/enabled", json={"enabled": True})).json())["enabled"] is True
            assert (await c.get("/api/m/phrase_probe/export")).status == 404
            assert (await (await c.post("/api/m/phrase_probe/clear", json={})).json())["latest"] is None

    asyncio.run(go())
