"""The trainer end to end with a toy family: a request in, a LoRA file out, pause and carry on, stop, the run records and the calls."""

import contextlib
import io
import threading
import time
import types

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from backend.assets import Assets
from backend.memory import Memory
from backend.model_files import Library
from backend.runner import ModelCache
from backend.training import lora as L
from backend.training import routes as train_routes
from backend.training import trainer as T

NAME, STEP, ALGORITHMS = "Toy", 32, ("LoRA",)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8, bias=False) for _ in range(2)])
        torch.manual_seed(0)
        for layer in self.layers:
            torch.nn.init.normal_(layer.weight, std=0.3)
        self.dtype = torch.float32

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


class Training:
    family, title, step, batch_limit, fps = "toy", NAME, STEP, 1, 24
    loaded = []

    def __init__(self, ctx, files, weights="stored", say=lambda _t: None):
        self.ctx = ctx
        self.net = Net()
        key = ("toy", id(self.net))
        self.names = ctx.cache.add(key, self.net, {"toy.net": self.net})
        Training.loaded.append(files)

    @staticmethod
    def frames(n):
        return max(5, n)

    @staticmethod
    def fit(available):
        return available

    def encode_text(self, text, precision="fp32"):
        g = torch.Generator().manual_seed(len(text))
        return torch.randn(8, generator=g)

    def encode_item(self, path, kind, size, frames, fps, start, media):
        img = media.picture(path)
        x = torch.tensor(list(img.resize((8, 1)).getdata()), dtype=torch.float32).mean(-1).reshape(1, 8) / 255.0
        return x, x * 0

    @contextlib.contextmanager
    def denoiser(self, shapes=None, waiting=0):
        with self.ctx.memory.use(self.names["toy.net"]) as module:
            yield module

    def targets(self, net):
        return [(f"layers.{i}", layer) for i, layer in enumerate(net.layers)]

    def loss(self, net, item, level, seed, criterion, hooks=None):
        out = net(item["video"] + item["cond"] * 0.1)
        return criterion(out, item["video"] * 0.5) / (level ** 2 + 0.5)


def png(color):
    out = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    assets = Assets(tmp_path / "assets")
    library = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    memory = Memory(device="cpu")
    runner = types.SimpleNamespace(device=torch.device("cpu"), memory=memory, library=library, assets=assets, cache=ModelCache(memory, limit=1),
                                   extras=ModelCache(memory, limit=2), exclusive=threading.RLock(), families={"toy": (None, "x")})
    trainer = T.Trainer(runner, assets, library, tmp_path / "state")
    monkeypatch.setattr(trainer, "families", lambda: {"toy": types.SimpleNamespace(Training=Training, NAME=NAME, STEP=STEP, ALGORITHMS=ALGORITHMS)})
    trainer.assets_made = [assets.put(png((10 * i, 90, 200 - 20 * i))) for i in range(3)]
    return trainer


def request(trainer, **settings):
    files = {p: {"name": p, "sha256": "0" * 64} for p in ("denoiser", "text_encoder", "video_vae", "audio_vae")}
    return {"set": "cats", "model": {"family": "toy", "files": files},
            "items": [{"asset": sha, "kind": "image", "name": f"{i}.png", "caption": f"cat {i}"} for i, sha in enumerate(trainer.assets_made)],
            "settings": {"name": "mine", "steps": 6, "rank": 4, "resolution": 64, "learning_rate": 0.02, "frames": 5, **settings}}


def wait_for(trainer, states, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        if trainer.book.state() in states:
            return trainer.book.snapshot()
        time.sleep(0.05)
    raise AssertionError(f"still {trainer.book.state()}: {trainer.book.snapshot()}")


def test_a_run_trains_saves_the_lora_and_leaves_a_record(rig):
    run = rig.start(request(rig))
    snap = wait_for(rig, ("done", "error"))
    assert snap["state"] == "done", snap
    assert snap["step"] == 6 and len(snap["loss"]) == 6 and snap["lora"] == "mine.safetensors"
    assert snap["loss"][-1] < snap["loss"][0]
    assert (rig.loras / "mine.safetensors").is_file()
    from safetensors.torch import load_file
    state = load_file(str(rig.loras / "mine.safetensors"))
    assert set(state) == {f"diffusion_model.layers.{i}.{k}" for i in range(2) for k in ("lora_down.weight", "lora_up.weight", "alpha")}
    assert state["diffusion_model.layers.0.lora_down.weight"].shape == (4, 8)
    [record] = rig.book.history()
    assert record["run"] == run and record["state"] == "done" and record["lora"] == "mine.safetensors"
    assert rig.book.record(run)["loss"] == snap["loss"] and rig.files_of(rig.book.record(run)) == ["mine.safetensors"]
    assert any(f.name == "mine.safetensors" for f in rig.library.files.values()), "the finished LoRA is in the server's list of model files"
    run2 = rig.start(request(rig))
    assert wait_for(rig, ("done",))["lora"] == "mine_2.safetensors" and run2 != run, "an earlier file is never overwritten"


def test_a_second_request_while_one_runs_is_refused_by_name(rig):
    rig.runner.exclusive.acquire()                           # a generation job holds the card
    try:
        rig.start(request(rig, steps=2))
        with pytest.raises(T.TrainError, match="going on already"):
            rig.start(request(rig, steps=2))
    finally:
        rig.runner.exclusive.release()
    assert wait_for(rig, ("done",))["state"] == "done"


def test_stop_is_heard_while_the_run_waits_for_the_card(rig):
    before = len(Training.loaded)
    rig.runner.exclusive.acquire()
    try:
        rig.start(request(rig))
        assert rig.stop()
        assert wait_for(rig, ("stopped",), seconds=5)["state"] == "stopped"
        assert len(Training.loaded) == before, "nothing is loaded for a run that was stopped"
    finally:
        rig.runner.exclusive.release()


def test_a_run_waiting_to_be_carried_on_can_be_paused_again(rig):
    rig.start(request(rig, steps=40, preview_every=3))
    snap = wait_for(rig, ("paused",))
    rig.thread.join(10)
    rig.runner.exclusive.acquire()
    try:
        rig.start(request(rig, steps=40, resume=snap["run"]))
        assert rig.pause()
        again = wait_for(rig, ("paused",), seconds=5)
        assert again["run"] == snap["run"] and again["loss"] == snap["loss"] and again["paused"] == snap["paused"]
    finally:
        rig.runner.exclusive.release()
    rig.start(request(rig, steps=5, resume=snap["run"]))
    assert wait_for(rig, ("done", "error"))["state"] == "done"


def test_a_paused_run_is_not_lost_to_a_new_one(rig):
    rig.start(request(rig, steps=40, preview_every=3))
    snap = wait_for(rig, ("paused",))
    with pytest.raises(T.TrainError, match="mine is paused at step 3"):
        rig.start(request(rig))
    assert rig.book.snapshot()["run"] == snap["run"]
    rig.stop()
    rig.start(request(rig))
    assert wait_for(rig, ("done", "error"))["state"] == "done"


def test_an_unreadable_item_is_named_before_the_model_loads(rig):
    before = len(Training.loaded)
    rig.assets_made.append(rig.assets.put(b"not a picture"))
    rig.start(request(rig))
    snap = wait_for(rig, ("done", "error"))
    assert "3.png cannot be read" in snap["error"] and len(Training.loaded) == before


def test_a_clip_too_short_to_train_on_is_named(rig, monkeypatch):
    lengths = dict(zip((str(rig.assets.path(a)) for a in rig.assets_made), (40, 3, 2)))
    monkeypatch.setattr(T.media, "size_of", lambda _p, _k: (64, 64))
    monkeypatch.setattr(T.media, "frames_at", lambda p, _r: lengths[str(p)])
    monkeypatch.setattr(Training, "fit", staticmethod(lambda n: n if n >= 5 else 0))
    asked = request(rig)
    for item in asked["items"]:
        item["kind"] = "video"
    rig.start(asked)
    error = wait_for(rig, ("done", "error"))["error"]
    assert "too short" in error and "1.png, 2.png" in error and "0.png" not in error


def test_pause_keeps_the_state_and_carrying_on_continues_the_same_run(rig):
    rig.start(request(rig, steps=40, preview_every=3, save_every=2))
    snap = wait_for(rig, ("paused",))
    assert snap["paused"]["reason"] == "preview" and snap["paused"]["step"] == 3 and snap["paused"]["preview"] == "mine_preview.safetensors"
    run = snap["run"]
    assert L.has_checkpoint(rig.checkpoints, run) and (rig.loras / "mine_preview.safetensors").is_file() and (rig.loras / "mine_step2.safetensors").is_file()
    before = snap["loss"]
    rig.start(request(rig, steps=40, preview_every=3, save_every=2, resume=run))
    snap = wait_for(rig, ("paused",))
    assert snap["run"] == run and snap["paused"]["step"] == 6 and snap["loss"][:3] == before and len(snap["loss"]) == 6
    assert rig.stop() and rig.book.state() == "stopped"
    assert not L.has_checkpoint(rig.checkpoints, run) and not (rig.loras / "mine_preview.safetensors").exists(), "a stopped run keeps neither its state nor its preview"
    assert (rig.loras / "mine_step2.safetensors").is_file(), "the copies saved along the way stay"


def test_the_person_can_pause_a_running_run_and_stop_ends_it(rig):
    rig.start(request(rig, steps=100000))
    wait_for(rig, ("training",))
    time.sleep(0.2)
    assert rig.pause()
    snap = wait_for(rig, ("paused",))
    assert snap["paused"]["reason"] == "user" and snap["step"] >= 1
    run = snap["run"]
    rig.start(request(rig, steps=100000, resume=run))
    wait_for(rig, ("training",))
    assert rig.stop()
    assert wait_for(rig, ("stopped",))["state"] == "stopped"


def test_a_resume_of_a_run_that_is_gone_says_so_and_a_bad_request_is_refused_by_name(rig):
    with pytest.raises(T.TrainError, match="saved state is gone"):
        rig.start(request(rig, resume="0123456789ab"))
    for bad, why in [({"steps": 0}, "steps"), ({"rank": 999}, "rank"), ({"optimizer": "Lion"}, "optimizer"), ({"bogus": 1}, "no training setting"),
                     ({"steps": True}, "steps"), ({"resolution": 100}, "multiple of 32")]:
        with pytest.raises(T.TrainError, match=why):
            rig.start(request(rig, **bad))
    r = request(rig)
    r["items"] = []
    with pytest.raises(T.TrainError, match="nothing in it"):
        rig.start(r)
    r = request(rig)
    r["items"][0]["asset"] = "f" * 64
    with pytest.raises(T.TrainError, match="never reached"):
        rig.start(r)
    r = request(rig)
    r["model"]["family"] = "nope"
    with pytest.raises(T.TrainError, match="cannot train"):
        rig.start(r)


def test_the_settings_can_be_asked_about_before_the_files_are_here(rig):
    r = request(rig)
    r["items"] = []
    rig.check_settings(r)
    r["settings"] = {**(r.get("settings") or {}), "resolution": 100}
    with pytest.raises(T.TrainError, match="multiple of 32"):
        rig.check_settings(r)


def test_a_failure_is_recorded_with_its_reason(rig, monkeypatch):
    monkeypatch.setattr(Training, "loss", lambda *a, **k: torch.tensor(float("nan"), requires_grad=True))
    rig.start(request(rig))
    snap = wait_for(rig, ("error",))
    assert "loss became" in snap["error"]
    assert rig.book.history()[0]["state"] == "error"


def test_the_calls(rig, monkeypatch):
    import asyncio

    async def go():
        app = web.Application()
        for method, path, handler in train_routes.routes(rig):
            app.router.add_route(method, path, handler)
        async with TestClient(TestServer(app)) as c:
            assert (await (await c.get("/api/m/training_lora/info")).json())["families"]["toy"]["step"] == 32
            bad = await c.post("/api/m/training_lora/start", json={"model": {}})
            assert bad.status == 400 and "family" in (await bad.json())["why"]
            ok = await c.post("/api/m/training_lora/start", json=request(rig))
            assert ok.status == 200
            run = (await ok.json())["run"]
            for _ in range(200):
                snap = await (await c.get("/api/m/training_lora/run?since=2")).json()
                if snap["state"] == "done":
                    break
                await asyncio.sleep(0.05)
            assert snap["state"] == "done" and snap["loss_from"] == 2 and len(snap["loss"]) == 4
            listing = (await (await c.get("/api/m/training_lora/runs")).json())["runs"]
            assert listing[0]["run"] == run and listing[0]["resumable"] is False
            rec = await (await c.get(f"/api/m/training_lora/runs/{run}")).json()
            assert rec["files"] == ["mine.safetensors"]
            got = await c.get(f"/api/m/training_lora/runs/{run}/lora")
            assert got.status == 200 and "mine.safetensors" in got.headers["Content-Disposition"] and (await got.read())[:8]
            assert (await c.get(f"/api/m/training_lora/runs/{run}/lora?file=../x")).status == 404
            assert (await (await c.post("/api/m/training_lora/run/pause")).json()) == {"paused": False}
            assert (await (await c.delete(f"/api/m/training_lora/runs/{run}")).json()) == {"deleted": True}
            assert (await c.get(f"/api/m/training_lora/runs/{run}")).status == 404
    asyncio.run(go())


def test_a_paused_run_is_carried_on_after_a_restart(rig, tmp_path, monkeypatch):
    run = rig.start(request(rig, steps=9, preview_every=3))
    snap = wait_for(rig, ("paused",))
    again = T.Trainer(rig.runner, rig.assets, rig.library, tmp_path / "state")
    monkeypatch.setattr(again, "families", rig.families)
    now = again.book.snapshot()
    assert now["state"] == "paused" and now["run"] == run and now["loss"] == snap["loss"] and now["paused"] == snap["paused"]
    assert not again.busy()
    again.start(request(rig, steps=9, resume=run))
    assert wait_for(again, ("done", "error"))["state"] == "done" and len(again.book.losses()) == 9
    assert T.Trainer(rig.runner, rig.assets, rig.library, tmp_path / "state").book.state() == "idle", "a finished run is not waiting"


def test_a_pause_whose_saved_state_is_gone_is_not_offered(rig, tmp_path):
    run = rig.start(request(rig, steps=9, preview_every=3))
    wait_for(rig, ("paused",))
    L.forget_checkpoint(rig.checkpoints, run)
    assert T.Trainer(rig.runner, rig.assets, rig.library, tmp_path / "state").book.state() == "idle"


def test_a_training_counts_as_work_and_is_paused_when_the_person_stops_the_backend_anyway(rig, tmp_path, monkeypatch):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from backend.app import Server
    from backend.jobs import Queue
    rig.runner.modules, rig.runner.missing_assets = {}, lambda m: []
    families = rig.families
    rig.runner.families = {}
    server = Server(Queue(tmp_path / "q", rig.runner, "t"), rig.runner, rig.assets, rig.library, tmp_path / "q", "t", restart_fn=lambda: None)
    rig.closed, server.trainer = server.trainer.closed, rig
    monkeypatch.setattr(rig, "families", families)
    stopped, step = [], Training.loss
    monkeypatch.setattr(server, "_do_stop", lambda: stopped.append(1))
    monkeypatch.setattr(Training, "loss", lambda self, *a, **k: time.sleep(0.02) or step(self, *a, **k))

    async def go():
        async with TestClient(TestServer(server.app())) as c:
            assert (await (await c.get("/api/health")).json())["busy"] is False
            rig.start(request(rig, steps=2000))
            while len(rig.book.losses()) < 2:
                await asyncio.sleep(0.02)
            assert (await (await c.get("/api/health")).json())["busy"] is True
            for call, body in (("/api/storage/clean", {}), ("/api/stop", {}), ("/api/restart", {"mode": "keep"})):
                r = await c.post(call, json=body)
                assert r.status == 409, call
            assert "A LoRA training is going on" in (await r.json())["error"]
            assert rig.assets.has(rig.assets_made[0]) and not stopped and rig.book.state() == "training"
            r = await c.post("/api/stop", json={"drop_queue": True})
            assert r.status == 202 and rig.book.state() == "paused", "its state is kept: it can be carried on"
            with pytest.raises(T.TrainError, match="stopping"):
                rig.start(request(rig))
    asyncio.run(go())


def test_a_server_that_is_told_to_leave_writes_the_training_down_first(rig, tmp_path, monkeypatch):
    """Quit, an update and Ctrl+C end the server: its way out pauses the run, and the file that tells the control process to wait is gone after."""
    import backend.__main__ as entry
    from backend.training.runbook import UNDER_WAY
    step = Training.loss
    monkeypatch.setattr(Training, "loss", lambda self, *a, **k: time.sleep(0.02) or step(self, *a, **k))
    queue = types.SimpleNamespace(start=lambda: None, stop=lambda: None, on_stuck=None)
    server = types.SimpleNamespace(trainer=rig, queue=queue, _do_restart=None, library=types.SimpleNamespace(hash_all=lambda stop: None, comfy=[]), key="k",
                                   install_wanted_addons=lambda: [], runner=rig.runner, app=None)
    mark = rig.book.folder / UNDER_WAY

    def serve(*_a):
        rig.start(request(rig, steps=2000))
        while len(rig.book.losses()) < 2:
            time.sleep(0.02)
        assert mark.is_file()
        raise KeyboardInterrupt
    monkeypatch.setattr(entry, "build", lambda *a: server)
    monkeypatch.setattr(entry, "stop_children", lambda **k: None)
    monkeypatch.setattr(entry, "_serve", serve)
    monkeypatch.setattr("backend.logfile.install", lambda root: None)
    monkeypatch.setenv("FUNUI_REQUIREMENTS", "")          # main() sets it for the process: this puts it back when the test ends
    was = entry.signal.getsignal(entry.signal.SIGTERM)
    try:
        with pytest.raises(KeyboardInterrupt):
            entry.main(["--worker", "--root", str(tmp_path)])
    finally:
        entry.signal.signal(entry.signal.SIGTERM, was)
    assert rig.book.state() == "paused" and not mark.exists()
    after = T.Trainer(rig.runner, rig.assets, rig.library, tmp_path / "state")
    assert after.book.state() == "paused" and L.has_checkpoint(after.checkpoints, after.book.snapshot()["run"]), "it can be carried on after the restart"


def test_held_blocks_are_whole_again_for_the_next_user_of_the_model(rig, monkeypatch):
    """Block swap leaves blocks in system memory; the memory manager must not think that they are on the card."""
    seen = []
    monkeypatch.setattr(Training, "blocks", lambda self, net: list(net.layers), raising=False)
    monkeypatch.setattr(rig.runner.memory, "take_back", lambda net: seen.append(net))
    rig.start(request(rig, steps=2, swap_blocks=1))
    assert wait_for(rig, ("done",)) and len(seen) == 1 and isinstance(seen[0], Net)
    rig.start(request(rig, steps=2))
    assert wait_for(rig, ("done",)) and len(seen) == 1


def test_the_blocks_kept_in_system_memory_are_named_before_the_model_goes_to_the_card(rig, monkeypatch):
    asked = []
    real = Training.denoiser
    monkeypatch.setattr(Training, "denoiser", lambda self, shapes=None, waiting=0: (asked.append(waiting), real(self, shapes))[1])
    rig.start(request(rig, steps=2, swap_blocks=1))
    wait_for(rig, ("done", "error"))
    assert asked == [1]


def test_a_lora_whose_name_looks_like_a_preview_is_never_removed_or_written_over(rig):
    own = rig.loras / "mine_preview.safetensors"
    rig.loras.mkdir(parents=True, exist_ok=True)
    own.write_bytes(b"somebody's own")
    rig.start(request(rig))
    assert wait_for(rig, ("done",))["lora"] == "mine.safetensors" and own.read_bytes() == b"somebody's own"
    rig.start(request(rig, name="anime_preview"))
    assert wait_for(rig, ("done",))["lora"] == "anime_preview.safetensors" and (rig.loras / "anime_preview.safetensors").is_file()
    rig.start(request(rig, steps=40, preview_every=2))                      # its own preview goes beside the other file, and only that one is replaced and removed
    snap = wait_for(rig, ("paused",))
    assert snap["paused"]["preview"] == "mine_preview_2.safetensors" and own.read_bytes() == b"somebody's own"
    rig.start(request(rig, steps=40, preview_every=2, resume=snap["run"]))
    assert wait_for(rig, ("paused",))["paused"]["preview"] == "mine_preview_2.safetensors"
    assert rig.stop() and not (rig.loras / "mine_preview_2.safetensors").exists() and own.read_bytes() == b"somebody's own"


def test_a_training_is_carried_on_with_the_settings_of_now(rig, monkeypatch):
    used = []
    real = L.optimizer_for

    def spy(name, params, lr):
        used.append(real(name, params, lr))
        return used[-1]
    monkeypatch.setattr(L, "optimizer_for", spy)
    rig.start(request(rig, steps=40, preview_every=2, learning_rate=0.02))
    run = wait_for(rig, ("paused",))["run"]
    rig.start(request(rig, steps=40, preview_every=2, learning_rate=1e-7, resume=run))
    assert wait_for(rig, ("paused",))["step"] == 4 and used[-1].param_groups[0]["lr"] == 1e-7
    assert used[-1].state, "the same kind of optimizer keeps its memory"
    rig.start(request(rig, steps=40, preview_every=2, optimizer="SGD", resume=run))
    snap = wait_for(rig, ("paused", "error"))
    assert snap["state"] == "paused" and snap["step"] == 6, snap["error"]
    loaded = len(used)
    with pytest.raises(T.TrainError, match="begun with LoRA, rank 4"):
        rig.start(request(rig, steps=40, preview_every=2, rank=8, resume=run))
    assert rig.book.state() == "paused" and len(used) == loaded, "refused before anything is loaded, and still paused"
    rig.stop()


def test_a_server_that_is_cut_off_finds_the_training_paused_at_its_last_copy(rig, tmp_path):
    rig.start(request(rig, steps=100000, save_every=5))
    end = time.time() + 20
    while not rig.book.waiting.is_file() and time.time() < end:
        time.sleep(0.02)
    saved = tmp_path / "cut"
    import shutil
    with rig.book.lock:
        shutil.copytree(rig.root / "runs", saved)
    rig.stop()
    wait_for(rig, ("stopped",))
    snap = T.RunBook(saved).snapshot()
    assert snap["state"] == "paused" and snap["paused"]["step"] % 5 == 0 and snap["paused"]["step"] == snap["step"] == len(snap["loss"])
    assert (rig.loras / snap["paused"]["preview"]).is_file()
    assert not rig.book.waiting.is_file(), "a stopped run is not offered again"


def test_each_run_lists_the_copies_it_saved_itself(rig):
    runs = []
    for steps in (4, 6):
        runs.append(rig.start(request(rig, steps=steps, save_every=2)))
        assert wait_for(rig, ("done", "error"))["state"] == "done"
    first, second = (rig.files_of(rig.book.record(r)) for r in runs)
    assert first == ["mine.safetensors", "mine_step2.safetensors"]
    assert second == ["mine_2.safetensors", "mine_step2_2.safetensors", "mine_step4.safetensors"]
    from safetensors.torch import load_file, save_file
    save_file(load_file(str(rig.loras / "mine.safetensors")), str(rig.loras / "mine_step9.safetensors"))          # from before a file said which run made it
    assert "mine_step9.safetensors" in rig.files_of(rig.book.record(runs[0]))
    assert rig.files_of({**rig.book.record(runs[1]), "name": "renamed"}) == second, "a new name of the LoRA hides none of them"


def test_a_state_that_does_not_fit_on_the_disk_leaves_nothing_behind(tmp_path, monkeypatch):
    lora = types.SimpleNamespace(pairs={"a": (torch.zeros(2), torch.zeros(2))})
    optimizer = types.SimpleNamespace(state_dict=dict)
    save = lambda: T.L.save_checkpoint(tmp_path, "0" * 12, lora, optimizer, 1, [], [], 0.0)        # noqa: E731
    save()

    def full(_state, path):
        path.write_bytes(b"half")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(T.torch, "save", full)
    with pytest.raises(OSError):
        save()
    assert [p.name for p in tmp_path.iterdir()] == ["0" * 12 + ".pt"], "the good one stays"
    (tmp_path / ("0" * 12 + ".pt.part")).write_bytes(b"of a server that was cut off")
    T.L.forget_checkpoint(tmp_path, "0" * 12)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad, words", [({"algorithm": "OFT", "rank": 1}, "rank of 2"), ({"name": "\u0436" * 130}, "too long"), ({"seed": 10 ** 20}, "seed must be"), ({"seed": -1}, "seed must be")])
def test_settings_that_could_only_fail_at_the_end_are_refused_at_the_start(bad, words):
    with pytest.raises(T.TrainError, match=words):
        T.settings_of({"name": "x", **bad})
    assert T.settings_of({"name": "\u0436" * 90, "algorithm": "OFT", "rank": 2, "seed": T.MAX_SEED})["rank"] == 2
