import hashlib
import json

import pytest

pytest.importorskip("torch")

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
