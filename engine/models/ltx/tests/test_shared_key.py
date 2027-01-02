"""One Taste key serves both video models. What an LTX clip taught must change nothing H3 is told, except the ideas, which are words."""

import json

import numpy as np
import pytest

from client import catalog, learning, stations, taste
from engine.models import h3
from engine.modules.attention_steering.tests.test_interpretation import bench  # noqa: F401 -- a fixture, used by name

from shared.settings import defaults

from .test_run import OWN, Control, Job, made, pytestmark, request  # noqa: F401

ALL = {"enabled": True, "interpret": True, "reader_adapter": True, "motion_adapter": True, "motion_taste": True, "favorites": True,
       "wide_interpret": True, "concepts": True}


def told(bench):  # noqa: F811
    """What each learning feature would hand H3 now."""
    found = stations.modules({"modules": sorted(catalog.module_decls())})
    learns = [i for i, d in found.items()
              if d.side == "both" and set(d.requires) <= set(h3.TRAITS) and learning.client_part(i) is not None]
    made = bench.request({"attention_steering": ALL})
    made["taste"] = {"key": "fox"}
    made["plan"] = [{"module": i} for i in learns]
    made["settings"] = {i: {**defaults(found[i].settings), "enabled": True, **(ALL if i == "attention_steering" else {})} for i in learns}
    np.random.seed(0)
    return json.loads(json.dumps(learning.prepare(made)[0].get("learned") or {}, default=str))


def test_what_ltx_learned_stays_out_of_h3(bench, made, monkeypatch):  # noqa: F811
    import random
    from engine.modules.attention_steering import adapter, client, motion_adapter
    for i in range(3):
        manifest, pending, _ = learning.prepare({**bench.request({"attention_steering": ALL}, seed=i), "taste": {"key": "fox"}})
        learning.finish(f"h3-{i}", pending, {"captures": bench.clip(manifest).captures})
        taste.rate(f"h3-{i}", "liked")
    random.seed(0)
    before = told(bench)
    for i, rating in enumerate(("liked", "disliked", "liked")):
        asked = request(made[2], attention_steering={"enabled": True, "reader_adapter": True, "motion_adapter": True}, ideas={"enabled": True},
                        size={"width": 128, "height": 128, "length": 33}, sampling={"seed": i})
        manifest, pending, _ = learning.prepare({**asked, "taste": {"key": "fox"}})
        manifest["learned"]["ideas"] = {"ideas": {"own": OWN}}
        job = Job(id=f"ltx-{i}", manifest=manifest)
        made[0](job, Control())
        learning.finish(job.id, pending, {"captures": job.captures})
        taste.rate(job.id, rating)
    held = {kind: len(taste.Handle("fox").rows(kind)) for kind in (client.KIND, adapter.KIND, motion_adapter.KIND, "ideas")}
    assert held == {client.KIND: 6, adapter.KIND: 6, motion_adapter.KIND: 6, "ideas": 3}
    random.seed(0)
    after = told(bench)
    assert set(before) == set(after)
    changed = [i for i in before if before[i] != after[i]]
    assert set(changed) <= {"ideas"}, changed
