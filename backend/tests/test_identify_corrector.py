import torch
from safetensors.torch import save_file

from backend import identify
from client import stations


def test_a_corrector_is_told_by_its_header_and_other_files_are_not_offered(tmp_path):
    good, bad = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file({"w": torch.zeros(1)}, str(good), {"h3_corrector": "{}"})
    save_file({"lora_A.weight": torch.zeros(1)}, str(bad))
    files = [{"name": p.name, "kind": "corrector", "sha256": p.name, "fits": identify.fits(p, "corrector")} for p in (good, bad)]
    assert [f["name"] for f in stations._model_files("corrector", {"models": files})] == ["a.safetensors"]
