"""Block influence: the server records per-block push on a tiny H3, the client keeps it per rating and answers the screens."""

import asyncio

import numpy as np
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from backend.hooks import RunHooks
from backend.modules import ModuleRun
from backend.sampling import steppers
from client import block_routes, learning, taste
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_influence import client as part, server
from engine.modules.block_map.tests.test_block_map import tiny_h3


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(taste, "ROOT", tmp_path / "taste")


def run_once(model, record=True, steps=4):
    hooks, captures = RunHooks(), {}
    run = ModuleRun("block_influence", {}, hooks, None, model=model, learned={"record": record}, captures=captures)
    server.sample(run)
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 3, 6, 6]), torch.Size([1, 6, 2, 5])]
    hooks.state.steps = steps
    out = model.denoise(cond, shapes, 3, torch.linspace(1.0, 0.0, steps + 1), steppers.STEPPERS["euler"], hooks.stepper(),
                        torch.device("cpu"), wrap=hooks.wrap, state=hooks.state, run_hooks=hooks)
    return captures.get("block_influence"), out[0]


def test_recording_captures_a_value_per_block_and_changes_no_picture():
    model = tiny_h3(blocks=5)
    off, plain = run_once(model, record=False)
    on, video = run_once(model, record=True)
    assert off is None and torch.equal(plain, video)
    assert set(on) == {"ratio", "raw", "novelty"}
    vec = learning.decode_array(on["raw"])
    assert vec.shape == (5,) and np.isfinite(vec).all() and (vec > 0).all()


def test_the_pass_that_fills_the_streaming_cache_is_not_measured():
    import types
    hooks, model = RunHooks(), tiny_h3(blocks=5)
    run = ModuleRun("block_influence", {}, hooks, None, model=model, learned={"record": True}, captures={})
    server.sample(run)
    hooks.state.payload = {"layout": types.SimpleNamespace(segments=[(0, 4, "video")])}
    seen = []
    run.values["history_cache"] = types.SimpleNamespace(capturing=True)
    hooks.wrap_block(0, lambda x: seen.append(1) or x + 1)(torch.ones(4, 8))
    hooks.state.steps = 1
    for hook in hooks.points["step_after"]:
        hook(0, None, None)
    assert seen == [1] and "block_influence" not in run.captures


def test_the_client_part_keeps_the_switch_and_needs_a_key_to_record():
    assert part.prepare(learning.PrepareRun("block_influence", {}, None))[0] == {"record": False}
    part.set_enabled(True)
    with pytest.raises(LookupError):
        part.prepare(learning.PrepareRun("block_influence", {}, None))
    got, cap = part.prepare(learning.PrepareRun("block_influence", {}, taste.Handle("fox")))
    assert got == {"record": True} and cap == {}


def feed(key, vecs_rewards):
    for i, (vec, reward) in enumerate(vecs_rewards):
        v = np.asarray(vec, dtype=np.float32)
        taste.capture(key, "block_influence", {"ratio": v, "raw": v * 2, "novelty": v * 0 + 0.5}, prompt_id=f"p{i}")
        taste.rate(f"p{i}", "liked" if reward > 0 else "disliked")


def test_profile_and_groups_read_the_rated_rows():
    feed("fox", [([1, 2, 3], 1), ([1, 2, 5], 1), ([3, 2, 1], -1), ([5, 2, 1], -1)])
    rows = taste.load("fox", "block_influence")["rows"]
    prof = block_routes.profile(rows)
    assert prof["used"] == 4 and prof["n_liked"] == 2 and prof["n_disliked"] == 2
    assert prof["difference"]["0"] < 0 < prof["difference"]["2"]
    assert abs(sum(prof["share"].values()) - 1) < 1e-6
    g = block_routes.groups(rows)
    assert g["counts"]["liked"] == 2 and g["counts"]["both"] == 2


def test_the_routes_answer_status_enabled_clear_and_export():
    feed("fox", [([1, 2, 3], 1), ([3, 2, 1], -1)])

    async def go():
        table = web.RouteTableDef()
        block_routes.register(table, "")
        app = web.Application()
        app.add_routes(table)
        async with TestClient(TestServer(app)) as c:
            st = await (await c.get("/api/m/block_influence/status?key=fox")).json()
            assert st["runs"] == 2 and st["enabled"] is False and st["problem"] is None
            en = await (await c.post("/api/m/block_influence/enabled", json={"enabled": True, "key": "fox"})).json()
            assert en["enabled"] is True
            assert (await c.get("/api/m/block_influence/groups?key=fox")).status == 200
            ex = await c.get("/api/m/block_influence/export?key=fox")
            assert ex.status == 200 and len(await ex.read()) > 0
            cl = await (await c.post("/api/m/block_influence/clear", json={"key": "fox"})).json()
            assert cl["runs"] == 0
            assert (await c.get("/api/m/block_influence/export?key=fox")).status == 404

    asyncio.run(go())
