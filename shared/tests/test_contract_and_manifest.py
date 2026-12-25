"""Declarations are refused when wrong; manifests are frozen, named by their content, and checked."""

import ast
import math
from pathlib import Path

import pytest

from shared import manifest, vocab
from shared.contract import validate, validate_model
from shared.settings import SchemaError

H = "b" * 64


def decl(**over):
    d = {"contract": vocab.CONTRACT_VERSION, "id": "x", "title": "X", "side": "server", "station": "sample"}
    d.update(over)
    return d


def test_good_declaration_loads():
    m = validate(decl(reads=["latent"], writes=["x.mine"], hooks=["model_call"]))
    assert m.joins_jobs and m.to_public()["hooks"] == ["model_call"]


@pytest.mark.parametrize("over, said", [
    ({"contract": 1}, "contract"),
    ({"id": "Bad-Id"}, "id"),
    ({"side": "cloud"}, "SIDE"),
    ({"station": "render"}, "STATION"),
    ({"side": "client", "station": "sample"}, "joins no station"),
    ({"side": "client", "station": "", "reads": ["latent"]}, "reads, writes and hooks nothing"),
    ({"reads": ["latents"]}, "no job value"),
    ({"writes": ["other.value"]}, "belongs to module"),
    ({"hooks": ["apply_model"]}, "no hook point"),
    ({"after": ["x"]}, "itself"),
    ({"reads": ["latent", "latent"]}, "twice"),
    ({"switch": "enabled"}, "SWITCH"),
    ({"settings": {"a": {"type": "bool", "default": True}}}, "mount"),
])
def test_wrong_declaration_is_refused(over, said):
    with pytest.raises(SchemaError, match=said):
        validate(decl(**over))


def test_model_declaration_needs_a_denoiser_and_known_needs():
    base = {"contract": 2, "family": "h3", "title": "H3", "components": ["denoiser"], "outputs": ["video", "audio"],
            "baseline": {"needs": ["prompt", "size", "length"]}}
    assert validate_model(base).outputs == ("video", "audio")
    with pytest.raises(SchemaError, match="denoiser"):
        validate_model({**base, "components": ["vae"]})
    with pytest.raises(SchemaError, match="does not know"):
        validate_model({**base, "baseline": {"needs": ["mood"]}})
    with pytest.raises(SchemaError, match="outputs"):
        validate_model({**base, "outputs": ["hologram"]})


def good_manifest():
    return {
        "manifest_version": manifest.MANIFEST_VERSION, "backend_version": "6.0.0-dev",
        "model": {"family": "sd15", "mode": "baseline", "files": {"denoiser": {"name": "m", "sha256": H}}},
        "inputs": {"prompt": "p", "negative": "", "media": {}},
        "size": {"width": 64, "height": 64, "length": 1, "fps": 24}, "seed": 1,
        "settings": {}, "plan": [], "outputs": ["picture"],
    }


def test_frozen_manifest_cannot_change_and_ignores_later_edits():
    m = good_manifest()
    jid, frozen = manifest.freeze(m)
    m["inputs"]["prompt"] = "changed afterwards"
    assert frozen["inputs"]["prompt"] == "p"
    with pytest.raises(TypeError):
        frozen["inputs"]["prompt"] = "x"
    assert manifest.job_id(manifest.thaw(frozen)) == jid


def test_id_changes_with_any_value_and_not_with_key_order():
    a = good_manifest()
    b = dict(reversed(list(good_manifest().items())))
    assert manifest.job_id(a) == manifest.job_id(b)
    b["seed"] = 2
    assert manifest.job_id(a) != manifest.job_id(b)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nan_and_infinity_are_refused(bad):
    m = good_manifest()
    m["settings"] = {"x": {"amount": bad}}
    with pytest.raises(manifest.ManifestError):
        manifest.freeze(m)


@pytest.mark.parametrize("path, value, said", [
    (("model", "files", "denoiser", "sha256"), "short", "sha256"),
    (("size", "width"), 0, "size.width"),
    (("size", "width"), True, "size.width"),
    (("seed",), -1, "seed"),
    (("outputs",), [], "outputs"),
    (("manifest_version",), 99, "manifest_version"),
])
def test_server_check_names_each_problem(path, value, said):
    m = good_manifest()
    target = m
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert any(said in p for p in manifest.check(m))


def test_shared_imports_nothing_heavy():
    """The client has no torch: nothing in shared/ may import torch, numpy, ComfyUI, core, server or modules."""
    banned = {"torch", "numpy", "comfy", "comfy_extras", "folder_paths", "core", "server", "modules", "safetensors"}
    root = Path(__file__).resolve().parents[1]
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] not in banned, f"{path.name} imports {name}"


def test_a_family_groups_modules_and_must_be_text():
    assert validate(decl(family="Taste")).to_public()["family"] == "Taste"
    assert validate(decl()).to_public()["family"] == "", "no family is allowed: the module stands alone"
    with pytest.raises(SchemaError, match="FAMILY"):
        validate(decl(family=3))
