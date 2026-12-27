"""Text reading, from the request the app sends to the tiny model's own layers."""

import pytest
import torch

from client import stations

from engine.models.h3 import server as h3
from engine.modules.text_reading import server as text_reading
from engine.tests import tiny_h3

DIALS = ("translator", "early", "middle", "late")


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(h3, "H3", tiny_h3.TinyH3)
    monkeypatch.setattr(h3, "mp4_bytes", lambda *a, **k: b"")
    return tiny_h3.Bench(tmp_path)


def clip(bench, **dials):
    return bench.clip(bench.request({"text_reading": {"enabled": True, **dials}} if dials else {}), job=f"{sorted(dials.items())}")


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.latents, b.latents))


def test_zero_is_the_plain_run(bench):
    assert same(clip(bench), clip(bench, **{name: 0.0 for name in DIALS}))


@pytest.mark.parametrize("name", DIALS)
def test_each_slider_reaches_the_model_and_leaves_no_trace(bench, name):
    plain = clip(bench)
    moved = clip(bench, **{name: 0.8})
    assert any("1.8x" in str(note) for note in moved.notes), moved.notes
    assert not same(plain, moved)
    assert same(plain, clip(bench))                  # the model is kept between runs: nothing of the slider stays on it


def test_only_the_word_rows_of_the_gates_are_scaled():
    tables = tuple(torch.ones(6, 4) for _ in range(6))
    out = text_reading.scale_word_gates(0.5)(None, (), tables)
    for i, table in enumerate(out):
        expected = torch.ones(6, 4)
        if i in text_reading.GATES:
            expected[[1, 4]] = 0.5
        assert torch.equal(table, expected)
    assert all(torch.equal(t, torch.ones(6, 4)) for t in tables)


def test_thirds_cover_every_block_once():
    for count in (1, 2, 12, 50):
        assert [i for part in text_reading.thirds(count) for i in part] == list(range(count))


@pytest.mark.parametrize("given, read", [(None, 0.0), ("", 0.0), ("x", 0.0), (float("nan"), 0.0), (float("inf"), 0.0), (7, 1.0), (-7, -1.0), ("0.5", 0.5)])
def test_broken_values(given, read):
    assert text_reading.amount({"early": given}, "early") == read


def test_it_is_listed_in_the_sampler_window(bench):
    listed = {m["id"]: m for m in stations.ui_manifest(bench.caps())["modules"]}["text_reading"]
    assert listed["category"] == "sampling" and set(listed["settings"]) == {"enabled", *DIALS}            # the Sampler window lists this kind
