"""Add-ons: what is offered, what a switch does, and what the next start installs."""

import asyncio
import json

import pytest

from core import addons, config, update


@pytest.fixture
def here(tmp_path, monkeypatch):
    """addons.json in a temp folder; `present` is the set of add-on ids whose packages 'are installed'."""
    monkeypatch.setattr(config, "ADDONS_FILE", tmp_path / "addons.json")
    present = set()
    monkeypatch.setattr(addons, "_present", lambda a: a["id"] in present)
    for a in addons.ADDONS:
        monkeypatch.setitem(a, "offered", lambda: True)
    return present


def state(aid):
    return next(a["state"] for a in addons.listing() if a["id"] == aid)


def test_nothing_is_wanted_until_asked(here):
    assert state("nvidia_rtx") == "available" and state("camera") == "available"
    assert not addons.enabled("camera")


def test_what_was_installed_before_add_ons_existed_stays_on(here):
    here.add("camera")
    assert state("camera") == "installed" and addons.enabled("camera")


def test_switching_on_waits_for_the_restart_and_off_keeps_the_packages(here):
    assert addons.set_wanted("nvidia_rtx", True)
    assert state("nvidia_rtx") == "pending" and not addons.enabled("nvidia_rtx")
    here.add("nvidia_rtx")                                   # the restart installed it
    assert state("nvidia_rtx") == "installed" and addons.enabled("nvidia_rtx")
    addons.set_wanted("nvidia_rtx", False)
    assert state("nvidia_rtx") == "disabled" and not addons.enabled("nvidia_rtx")


def test_an_add_on_this_machine_cannot_run_is_not_offered(here, monkeypatch):
    monkeypatch.setitem(addons._BY_ID["nvidia_rtx"], "offered", lambda: False)
    assert [a["id"] for a in addons.listing()] == ["camera", "lora_training"]
    assert addons.set_wanted("nvidia_rtx", True) is False
    assert addons.set_wanted("no-such-addon", True) is False


def test_install_lines_skips_what_is_present_and_moves_nothing(monkeypatch):
    seen = {}
    monkeypatch.setattr(update, "_installed_version", lambda n: "1" if n == "gguf" else None)
    monkeypatch.setattr(update, "_pip_freeze", lambda: {"torch": "2.10.0"})
    monkeypatch.setattr(update, "_install_each", lambda status, path, before, note, timeout, broken:
                        seen.update(lines=status["install"], pins=open(path).read()) or {"ok": True})
    update.install_lines(["gguf", "nvidia-vfx>=0.2"])
    assert seen["lines"] == ["nvidia-vfx>=0.2"]
    assert "torch==2.10.0" in seen["pins"]


def test_an_add_on_this_machine_cannot_run_is_not_enabled_even_if_wanted_and_installed(here, monkeypatch):
    here.add("nvidia_rtx")
    addons.set_wanted("nvidia_rtx", True)
    assert addons.enabled("nvidia_rtx")
    monkeypatch.setitem(addons._BY_ID["nvidia_rtx"], "offered", lambda: False)     # the folder moved to a machine without the card
    assert not addons.enabled("nvidia_rtx")


def test_lora_training_starts_on_when_its_package_is_already_there(here):
    here.add("lora_training")
    assert addons.enabled("lora_training")
    assert next(a["state"] for a in addons.listing() if a["id"] == "lora_training") == "installed"
    addons.set_wanted("lora_training", False)
    assert not addons.enabled("lora_training")


def test_the_camera_add_on_pins_the_preshed_that_can_load_spacy_models():
    camera = next(a for a in addons.ADDONS if a["id"] == "camera")
    assert addons.PRESHED_PIN in camera["requires"]


def test_preshed_3_0_14_is_flagged_and_older_is_not(monkeypatch):
    from importlib import metadata
    for have, bad in (("3.0.14", True), ("3.0.13", False), ("3.1.0", True)):
        monkeypatch.setattr(metadata, "version", lambda _n, have=have: have)
        assert addons.preshed_broken() is bad


def test_rtx_upscaling_and_frame_generation_share_one_add_on_and_require_a_compatible_package():
    rtx = addons._BY_ID["nvidia_rtx"]
    assert rtx["title"] == "NVIDIA RTX"
    assert rtx["requires"] == ("nvidia-vfx>=0.2",)
    assert rtx["floors"] == {"nvidia-vfx": "0.2"}


def test_an_old_nvidia_vfx_is_not_present_for_the_combined_rtx_add_on(monkeypatch):
    monkeypatch.setattr(addons.importlib.util, "find_spec", lambda m: object())
    for have, ok in (("0.1.0.1", False), ("0.2.0.0", True), ("0.10.0", True)):
        monkeypatch.setattr(update, "_installed_version", lambda n, have=have: have)
        assert addons._present(addons._BY_ID["nvidia_rtx"]) is ok


def test_legacy_rtx_switches_in_addons_file_migrate_to_the_combined_id(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ADDONS_FILE", tmp_path / "addons.json")
    monkeypatch.setattr(addons, "_present", lambda _a: True)
    monkeypatch.setitem(addons._BY_ID["nvidia_rtx"], "offered", lambda: True)
    config.ADDONS_FILE.write_text(json.dumps({"wanted": ["nvidia_vsr", "nvidia_framegen"]}), encoding="utf-8")

    assert addons._wanted(addons._read()) == {"nvidia_rtx"}
    assert addons.enabled("nvidia_vsr")


def _pip(monkeypatch, installed, freeze):
    seen = {}
    monkeypatch.setattr(update, "_installed_version", lambda n: installed.get(n))
    monkeypatch.setattr(update, "_pip_freeze", lambda: freeze)
    monkeypatch.setattr(update, "_install_each", lambda status, path, before, note, timeout, broken:
                        seen.update(lines=status["install"], pins=open(path).read()) or {"ok": True})
    return seen


def test_frame_generation_moves_an_old_nvidia_vfx_up_and_nothing_else(monkeypatch):
    seen = _pip(monkeypatch, {"nvidia-vfx": "0.1.0.1"}, {"torch": "2.10.0", "nvidia-vfx": "0.1.0.1"})
    update.install_lines(["nvidia-vfx>=0.2"], upgrade=("nvidia-vfx",))
    assert seen["lines"] == ["nvidia-vfx>=0.2"]
    assert "torch==2.10.0" in seen["pins"] and "nvidia-vfx" not in seen["pins"]


def test_super_resolution_never_moves_a_newer_nvidia_vfx_back(monkeypatch):
    seen = _pip(monkeypatch, {"nvidia-vfx": "0.2.0.0"}, {"nvidia-vfx": "0.2.0.0"})
    assert update.install_lines(["nvidia-vfx>=0.2"])["ran"] is False and not seen          # present: nothing to do, in either order
    assert update.install_lines(["nvidia-vfx>=0.2"], upgrade=("nvidia-vfx",))["ran"] is False   # already at the floor


def test_an_unreadable_add_on_list_is_set_aside_and_said(tmp_path, monkeypatch):
    from core import addons, config
    path = tmp_path / "addons.json"
    monkeypatch.setattr(config, "ADDONS_FILE", path)
    path.write_text("{not json", encoding="utf-8")
    assert addons._read() is None
    assert (tmp_path / "addons.json.bad").exists() and not path.exists()


def test_an_add_on_list_in_the_wrong_shape_is_set_aside_and_an_older_copy_is_kept(tmp_path, monkeypatch):
    from core import addons, config
    path = tmp_path / "addons.json"
    monkeypatch.setattr(config, "ADDONS_FILE", path)
    (tmp_path / "addons.json.bad").write_text("old", encoding="utf-8")
    path.write_text('["lora_training"]', encoding="utf-8")
    assert addons._read() is None
    assert (tmp_path / "addons.json.bad").read_text(encoding="utf-8") == "old" and (tmp_path / "addons.json.bad2").exists()


def test_an_add_on_entry_in_the_wrong_shape_is_set_aside_not_crashed_on(tmp_path, monkeypatch):
    from core import addons, config
    path = tmp_path / "addons.json"
    monkeypatch.setattr(config, "ADDONS_FILE", path)
    path.write_text('{"wanted": [], "failed": "oops"}', encoding="utf-8")
    assert addons._read() is None and (tmp_path / "addons.json.bad").exists()


def test_a_package_whose_install_was_cut_off_is_not_present(monkeypatch, tmp_path):
    from importlib import metadata
    folder = tmp_path / "halfpack"
    folder.mkdir()
    (folder / "__init__.py").write_text("raise ImportError('half of it is missing')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    addon = {"id": "x", "requires": ("halfpack>=1",), "modules": ("halfpack",)}
    assert addons._present(addon) is False
    record = tmp_path / "halfpack_gpu-1.2.dist-info"                         # another build of it, whole
    record.mkdir()
    (record / "METADATA").write_text("Metadata-Version: 2.1\nName: halfpack-gpu\nVersion: 1.2\n")
    metadata.MetadataPathFinder.invalidate_caches()
    assert addons._present(addon) is True


def test_the_torch_switch_looks_for_room_where_the_packages_are_too(monkeypatch):
    import types
    from core import torch_swap
    asked = []

    def usage(place):
        asked.append(str(place))
        return types.SimpleNamespace(free=0 if "packages" in str(place) else 10 ** 13)
    monkeypatch.setattr(torch_swap.shutil, "disk_usage", usage)
    monkeypatch.setattr(torch_swap, "_pip", lambda *a, **k: pytest.fail("nothing is downloaded"))
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch_swap, "_version", lambda p: "2.9.0+cu126" if p == "torch" else None)
    said = torch_swap.swap(tag="cu130")
    assert said["installed"] is False and "Not enough free disk" in said["message"], (said, asked)
