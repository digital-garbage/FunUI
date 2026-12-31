import hashlib
import json
import os

import pytest

torch = pytest.importorskip("torch")

from backend.assets import AssetError, Assets  # noqa: E402
from backend.model_files import Library, comfy_installs, extra_paths  # noqa: E402


def test_chunked_upload_resumes_and_checks_hash(tmp_path):
    a = Assets(tmp_path)
    data = bytes(range(256)) * 1000
    sha = hashlib.sha256(data).hexdigest()
    assert a.write_chunk(sha, 0, data[:1000], len(data)) == 1000
    assert a.received(sha) == 1000 and not a.has(sha)
    with pytest.raises(AssetError, match="continues at byte 1000"):
        a.write_chunk(sha, 0, data[:1000], len(data))
    assert a.write_chunk(sha, 1000, data[1000:], len(data)) == len(data)
    assert a.has(sha) and a.path(sha).read_bytes() == data and a.received(sha) == 0


def test_wrong_content_never_becomes_an_asset(tmp_path):
    a = Assets(tmp_path)
    sha = hashlib.sha256(b"right").hexdigest()
    with pytest.raises(AssetError, match="does not match"):
        a.write_chunk(sha, 0, b"wrong", 5)
    assert not a.has(sha) and a.received(sha) == 0


def test_bad_names_and_overruns(tmp_path):
    a = Assets(tmp_path)
    with pytest.raises(AssetError):
        a.path("../etc/passwd")
    sha = hashlib.sha256(b"abc").hexdigest()
    with pytest.raises(AssetError, match="past"):
        a.write_chunk(sha, 0, b"abcd", 3)


def _safetensors(path, n=4):
    header = json.dumps({"w": {"dtype": "F32", "shape": [n], "data_offsets": [0, 4 * n]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * (4 * n))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _comfy(root):
    (root / "comfy").mkdir(parents=True)
    (root / "models" / "checkpoints").mkdir(parents=True)
    return root


def test_finds_models_in_comfy_and_extra_paths_without_touching_them(tmp_path):
    comfy = _comfy(tmp_path / "ComfyUI")
    a = _safetensors(comfy / "models" / "checkpoints" / "sd15.safetensors")
    elsewhere = tmp_path / "big-disk"
    b = _safetensors(elsewhere / "vae" / "x.safetensors", 8)
    (comfy / "extra_model_paths.yaml").write_text(f"mine:\n  base_path: {elsewhere}\n  vae: vae\n")
    before = sorted((p, p.stat().st_mtime_ns) for p in comfy.rglob("*"))
    lib = Library(tmp_path / "funui" / "models", tmp_path / "funui" / "state", [str(comfy)], guess_comfy=False)
    files = {f.path.name: f for f in lib.scan()}
    assert files["sd15.safetensors"].kind == "checkpoint" and files["x.safetensors"].kind == "vae"
    assert files["x.safetensors"].source.startswith("comfyui")
    assert lib.find(b).name == "x.safetensors" and lib.find(a).name == "sd15.safetensors"
    assert sorted((p, p.stat().st_mtime_ns) for p in comfy.rglob("*")) == before      # read only
    with pytest.raises(FileNotFoundError):
        lib.find("0" * 64)


def test_comfy_install_needs_models_and_comfy_folders(tmp_path):
    (tmp_path / "notcomfy" / "models").mkdir(parents=True)
    assert comfy_installs([str(tmp_path / "notcomfy")], guess=False) == []
    assert comfy_installs([str(_comfy(tmp_path / "c"))], guess=False) == [(tmp_path / "c").resolve()]


def test_broken_extra_paths_file_is_skipped(tmp_path):
    comfy = _comfy(tmp_path / "c")
    (comfy / "extra_model_paths.yaml").write_text("::: not yaml [")
    assert extra_paths(comfy) == []


def test_clean_empties_temp_only(tmp_path):
    a = Assets(tmp_path)
    kept = a.put(b"a result")
    sha = hashlib.sha256(b"half").hexdigest()
    a.write_chunk(sha, 0, b"ha", 4)
    (a.temp / "job-scratch.bin").write_bytes(b"x")
    assert a.clean_temp() == 2
    assert a.has(kept) and a.received(sha) == 0 and a.parts.is_dir()


def test_a_file_replaced_with_the_same_size_is_hashed_again(tmp_path):
    import os
    folder = tmp_path / "models" / "checkpoints"
    path = folder / "m.safetensors"
    a = _safetensors(path)
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    lib.scan()
    assert lib.find(a) == path.resolve()
    data = bytearray(path.read_bytes())
    data[-1] = 7
    path.write_bytes(bytes(data))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    b = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(FileNotFoundError):
        lib.find(a)                                   # the old content is gone: never handed out
    assert lib.find(b) == path.resolve()


def test_one_vanished_file_does_not_stop_the_search(tmp_path):
    folder = tmp_path / "models" / "checkpoints"
    _safetensors(folder / "a.safetensors")
    b = _safetensors(folder / "b.safetensors", 8)
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    lib.scan()
    (folder / "a.safetensors").unlink()
    assert lib.find(b).name == "b.safetensors"


def test_damaged_headers_are_named(tmp_path):
    from backend.weights import WeightsError, header
    for body in (b"[1,2]", b'{"w": {"dtype": "F32"}}'):
        p = tmp_path / "x.safetensors"
        p.write_bytes(len(body).to_bytes(8, "little") + body)
        with pytest.raises(WeightsError):
            header(p)


def test_key_file_is_private_from_the_start(tmp_path):
    import os
    import stat as st
    from backend.app import load_key
    old = os.umask(0o022)
    try:
        key = load_key(tmp_path)
    finally:
        os.umask(old)
    mode = st.S_IMODE((tmp_path / "key").stat().st_mode)
    assert mode == 0o600 and len(key) >= 32 and load_key(tmp_path) == key


def test_model_cache_drops_the_oldest(tmp_path):
    from backend.memory import Memory
    from backend.runner import ModelCache
    mem = Memory()
    cache = ModelCache(mem, limit=1)
    a = cache.add("a", "A", {"unet": torch.nn.Linear(2, 2)})
    assert cache.get("a")[0] == "A" and a["unet"] in mem.parts
    cache.add("b", "B", {"unet": torch.nn.Linear(2, 2)})
    assert a["unet"] not in mem.parts and len(mem.parts) == 1          # adding "b" pushed "a" out
    assert cache.get("c") is None and not mem.parts                     # a model about to load takes the room first: "b" goes before "c" is built


def test_model_cache_registers_all_parts_or_none():
    from backend.memory import Memory
    from backend.runner import ModelCache

    class Bad(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Linear(1, 1)

    mem = Memory()
    cache = ModelCache(mem)
    with pytest.raises(ValueError):
        cache.add("k", "M", {"ok": torch.nn.Linear(1, 1), "bad": Bad()}, stream={"bad": "x"})
    assert mem.parts == {}
    cache.add("k", "M", {"ok": torch.nn.Linear(1, 1)})


def test_the_models_folder_inside_the_install_is_looked_in_too(tmp_path):
    installed = tmp_path / "FunUI" / "models"
    (installed / "loras").mkdir(parents=True)
    (installed / "loras" / "style.safetensors").write_bytes(b"x" * 64)
    lib = Library(tmp_path / "data" / "models", tmp_path / "state", guess_comfy=False, also=[installed])
    found = lib.scan()
    assert [(f.name, f.kind) for f in found] == [("style.safetensors", "lora")]


def test_a_file_put_in_a_model_folder_after_the_start_is_listed_on_the_next_look(tmp_path):
    folder = tmp_path / "models" / "diffusion_models"
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    lib.scan()
    assert lib.listing() == []
    folder.mkdir(parents=True)
    (folder / "h3-q4.gguf").write_bytes(b"GGUF" + b"\0" * 64)
    assert lib.refresh(max_age=0) is True
    assert [f["name"] for f in lib.listing()] == ["h3-q4.gguf"] and lib.listing()[0]["kind"] == "denoiser"
    assert lib.refresh(max_age=3600) is False             # a look a moment ago is not repeated for every request


def test_a_torch_adapter_is_listed_as_a_spark_adapter_and_never_as_a_lora(tmp_path):
    (tmp_path / "models" / "loras").mkdir(parents=True)
    (tmp_path / "models" / "spark").mkdir(parents=True)
    (tmp_path / "models" / "loras" / "adapter.pt").write_bytes(b"a")
    (tmp_path / "models" / "spark" / "second.pt").write_bytes(b"b")
    (tmp_path / "models" / "loras" / "plain.safetensors").write_bytes(b"c")
    (tmp_path / "models" / "vae").mkdir()
    (tmp_path / "models" / "vae" / "not_a_vae.pt").write_bytes(b"d")
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    got = {f.name: f.kind for f in lib.scan()}
    assert got == {"adapter.pt": "spark_adapter", "second.pt": "spark_adapter", "plain.safetensors": "lora"}


def test_small_pickable_files_are_hashed_before_the_big_checkpoints(tmp_path):
    from backend.model_files import Library
    (tmp_path / "models" / "checkpoints").mkdir(parents=True)
    (tmp_path / "models" / "spark").mkdir(parents=True)
    (tmp_path / "models" / "checkpoints" / "base.safetensors").write_bytes(b"x" * 100)
    (tmp_path / "models" / "spark" / "adapter.pt").write_bytes(b"y" * 500)
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    lib.scan()
    order = []
    lib.hash = lambda f: order.append(f.path.name)
    lib.hash_all()
    assert order == ["adapter.pt", "base.safetensors"]


def test_a_weight_stored_as_integers_is_not_quietly_cast_to_floats():
    import torch
    import pytest
    from backend import weights
    module = torch.nn.Linear(2, 2)
    state = {k: v.clone() for k, v in module.state_dict().items()}
    state["weight"] = torch.tensor([[100, -100], [50, 3]], dtype=torch.int8)
    with pytest.raises(weights.WeightsError, match="stored as"):
        weights.assign(module, state, "test")


def test_two_files_of_one_name_can_be_told_apart_and_a_copy_is_listed_once(tmp_path):
    models, other = tmp_path / "models", tmp_path / "other"
    _safetensors(models / "loras" / "a" / "x.safetensors", 4)
    _safetensors(models / "loras" / "b" / "x.safetensors", 8)
    _safetensors(other / "loras" / "a" / "x.safetensors", 16)
    _safetensors(models / "loras" / "copy" / "x.safetensors", 4)
    lib = Library(models, tmp_path / "state", guess_comfy=False, also=[other])
    lib.scan()
    lib.hash_all()
    listed = lib.listing()
    names = [f["name"] for f in listed]
    assert len(names) == 3 == len(set(names)) and all(n.endswith("/x.safetensors") for n in names)
    assert len({f["sha256"] for f in listed}) == 3
    assert all(f.sha256 == shown["sha256"] for f, shown in lib.named())


def test_a_file_added_later_never_takes_over_the_name_another_was_picked_by(tmp_path):
    models, other = tmp_path / "models", tmp_path / "other"
    _safetensors(other / "text_encoders" / "q.safetensors", 4)
    lib = Library(models, tmp_path / "state", guess_comfy=False, also=[other])

    def listed():
        lib.scan(), lib.hash_all()
        return lib.listing()
    first = listed()[0]
    assert first["name"] == "q.safetensors"
    _safetensors(models / "text_encoders" / "q.safetensors", 8)
    both = {f["name"]: f for f in listed()}
    assert sorted(both) == ["models/text_encoders/q.safetensors", "other/text_encoders/q.safetensors"]
    assert both["other/text_encoders/q.safetensors"]["sha256"] == first["sha256"] and all("q.safetensors" in f["also"] for f in both.values())
    (models / "text_encoders" / "q.safetensors").unlink()
    alone = listed()
    assert [f["name"] for f in alone] == ["q.safetensors"] and "other/text_encoders/q.safetensors" in alone[0]["also"]


def test_a_file_cut_short_fits_no_model(tmp_path):
    from backend import identify
    path = tmp_path / "m.safetensors"
    _safetensors(path, 64)
    whole = path.read_bytes()
    for kept in (len(whole) - 10, 20, 4):                    # cut in the weights, in the header, and in its first bytes
        path.write_bytes(whole[:kept])
        assert identify.fits(path, "denoiser") == []


def test_a_gguf_cut_short_fits_no_model(tmp_path):
    gguf = pytest.importorskip("gguf")
    import numpy as np
    from backend import identify
    path = tmp_path / "m.gguf"
    w = gguf.GGUFWriter(str(path), "test")
    w.add_tensor("a.weight", np.ones((64, 64), dtype=np.float16))
    w.add_tensor("b.weight", np.ones((64, 64), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    path.write_bytes(path.read_bytes()[:-5000])
    assert identify.fits(path, "denoiser") == []


def test_a_result_that_cannot_be_stored_leaves_nothing_behind(tmp_path, monkeypatch):
    import backend.assets as mod
    a = Assets(tmp_path)

    def full(*_a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(mod.os, "replace", full)
    with pytest.raises(OSError):
        a.put(b"data")
    assert not list(tmp_path.rglob("*.tmp"))


def test_pieces_of_a_run_that_ended_with_the_server_go_at_the_next_start(tmp_path):
    from types import SimpleNamespace
    from backend.__main__ import build
    from backend.assets import Assets
    from backend.jobs import Cancelled, Job, Queue
    from backend.runner import JobContext, Runner
    assets = Assets(tmp_path)
    queue = Queue(tmp_path / "state", None, "1")
    held = {}

    def control(job):
        def partial(kind, sha, frames, total, part=False):
            job.partial = {"parts": [*((job.partial or {}).get("parts") or []), sha]}
        return SimpleNamespace(partial=partial)

    def piece(job, data):
        ctx = JobContext.__new__(JobContext)
        ctx.assets, ctx.control = assets, control(job)
        return ctx.partial(data, "video", 1, 3, part=True)
    cut, done, stopped = Job("cut", {}), Job("done", {}), Job("stopped", {})
    lost, shared = piece(cut, b"cut off"), piece(cut, b"in a finished one too")
    runner = Runner(None, assets, "cpu")
    runner._call = lambda job, control: {"video_parts": [piece(job, b"whole"), shared]}
    done.results, done.state = runner(done, None), "done"
    queue._save(done)

    def cancelled(job, control):
        held["sha"] = piece(job, b"stopped")
        raise Cancelled()
    runner._call = cancelled
    with pytest.raises(Cancelled):
        runner(stopped, None)
    assert not assets.has(held["sha"]) and assets.has(lost)
    server = build(tmp_path, guess_comfy=False, device="cpu")
    assert not server.assets.has(lost) and all(server.assets.has(sha) for sha in done.results["video_parts"])
    assert not list(assets.unfinished.iterdir())


def test_a_file_no_picker_offers_is_named_in_the_log_once_with_the_reason(tmp_path, caplog):
    caplog.set_level("INFO")
    folder = tmp_path / "models" / "diffusion_models"
    _safetensors(folder / "strange.safetensors", 64)
    whole = (folder / "strange.safetensors").read_bytes()
    (folder / "cut.safetensors").write_bytes(whole[:-10])
    (folder / "empty.safetensors").write_bytes(b"")
    (folder / "login.safetensors").write_bytes(b'{"error":"Unauthorized","message":"log in to download"}')
    for f in folder.iterdir():
        os.utime(f, (1, 1))
    (folder / "growing.safetensors").write_bytes(whole[:-10])
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    lib.scan()
    assert all(f["fits"] == [] for f in lib.listing())
    text = caplog.text
    assert "cut.safetensors is cut short" in text and "empty.safetensors is too short" in text and "login.safetensors is a web page" in text
    assert "match no model FunUI knows for that folder: diffusion_models/strange.safetensors" in text and "Not offered: growing" not in text
    caplog.clear()
    lib.scan()
    lib.listing()
    assert "Not offered" not in caplog.text


def test_a_download_saved_without_its_ending_is_found_by_its_content(tmp_path):
    folder = tmp_path / "models" / "loras"
    _safetensors(folder / "x.safetensors", 4)
    whole = (folder / "x.safetensors").read_bytes()
    (folder / "x.safetensors").unlink()
    (folder / "12345?type=Model&format=SafeTensor").write_bytes(whole)
    (folder / "678").write_bytes(whole + b"")
    (folder / "README").write_text("about these files")
    (folder / "x.safetensors.part").write_bytes(whole)
    (folder / "login").write_bytes(b"<!DOCTYPE html><html></html>")
    lib = Library(tmp_path / "models", tmp_path / "state", guess_comfy=False)
    for _again in range(2):
        assert sorted(f.name for f in lib.scan()) == ["12345?type=Model&format=SafeTensor", "678"]
