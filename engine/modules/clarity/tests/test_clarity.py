import json
from types import SimpleNamespace

import pytest
import torch

from backend.hooks import RunHooks
from backend.modules import Stations, feature_modules
from backend.runner import model_families
from client import stations
from engine.modules.clarity import server


def render(x, **settings):
    values = {"pictures": x}
    server.post(SimpleNamespace(settings={"enabled": True, **settings}, values=values, note=lambda _: None))
    return values["pictures"]


def test_steepens_soft_edges_without_ringing_or_touching_flat_noise():
    ramp = torch.tensor([40, 40, 80, 160, 200, 200]) / 255
    x = ramp.view(1, 1, -1, 1).expand(1, 3, -1, 3)
    out = render(x)[0, 1, :, 0]
    assert ramp[0] <= out[2] < ramp[2] and ramp[3] < out[3] <= ramp[-1]
    assert torch.equal(out[[0, 1, 4, 5]], ramp[[0, 1, 4, 5]])
    noisy = 0.5 + torch.rand(1, 8, 9, 3) * 0.015
    assert torch.equal(render(noisy), noisy)
    assert not torch.equal(render(noisy, noise=0), noisy)
    assert render(x, edges=0, detail=0) is x
    assert render(x, enabled=False) is x


@pytest.mark.parametrize("colour", [True, False])
def test_local_limits_colour_and_chunk_boundaries(colour):
    x = torch.rand(11, 9, 13, 3, generator=torch.Generator().manual_seed(2))
    opts = dict(edges=1, detail=1, colour=colour)
    out = render(x, **opts)
    assert torch.equal(out, torch.cat([render(x[:3], **opts), render(x[3:], **opts)]))
    assert 0 <= out.min() and out.max() <= 1
    if colour:
        shift = out - x
        assert torch.allclose(shift, shift[..., :1], atol=1e-6)
        weights = torch.tensor([0.299, 0.587, 0.114])
        x, out = x @ weights, out @ weights
    lo, hi = x.clone(), x.clone()
    for axis in (1, 2):
        for offset in (-1, 1):
            nearby = x.index_select(axis, (torch.arange(x.size(axis)) + offset).clamp(0, x.size(axis) - 1))
            lo, hi = torch.minimum(lo, nearby), torch.maximum(hi, nearby)
    assert (out >= lo - 1e-6).all() and (out <= hi + 1e-6).all()


def test_post_runs_in_h3_without_export_and_overrides_smoothing_for_this_run_only():
    installed = feature_modules()
    caps = {"backend_version": "6.0.0", "families": {"h3": model_families()["h3"][0].to_public()},
            "modules": sorted(installed), "models": [{"name": n, "kind": k, "sha256": c * 64} for n, k, c in
                                                    (("dit", "denoiser", "b"), ("te", "text_encoder", "c"), ("vv", "vae", "d"))]}
    slots = stations.slots_for("h3", caps)
    slots, _ = stations.apply_inputs(slots, {"prompt": {"text": "a fox"}})
    settings = next(s for s in slots if s.get("hidden"))["inputs"]
    assert installed["clarity"][0].category == "post"
    assert not any(s["module"] == "clarity" for s in stations.plan(slots, caps)["prompt"]["plan"])
    settings["settings"] = json.dumps({"clarity": {"enabled": True}, "output_save": {"smoothing": "strong"}})
    manifest = stations.plan(slots, caps)["prompt"]
    assert [s["module"] for s in manifest["plan"] if s["station"] == "post"] == ["clarity", "output_save"]
    job = Stations(manifest, installed)
    assert job.busy("post")
    x = torch.rand(2, 24, 36, 3)
    values = {"pictures": x, "stream": {}, "chunk": 0}
    job.join("post", None, RunHooks(), values=values)
    assert torch.equal(values["pictures"], render(x))
    assert manifest["settings"]["output_save"]["smoothing"] == "strong"
