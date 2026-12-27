"""Text reading, from the request the app sends to the tiny model's own layers."""

import pytest
import torch

from client import stations

from engine.models.h3 import server as h3
from engine.models.h3 import text_encoder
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
    assert listed["category"] == "sampling" and set(listed["settings"]) == {"enabled", "reading", "unstamp", "memory", *DIALS}            # the Sampler window lists this kind


def test_memory_reaches_the_model_and_leaves_no_trace(bench):
    plain = clip(bench)
    moved = clip(bench, memory=0.5)
    assert any("into 3 model call(s)" in str(note) for note in moved.notes), moved.notes          # 4 steps, and the first has nothing to remember
    assert not same(plain, moved)
    assert same(plain, clip(bench))


@pytest.mark.parametrize("reading", ["twice", "imagine", "at_once"])
def test_reading_reaches_the_model_and_leaves_no_trace(bench, monkeypatch, reading):
    plain = clip(bench)
    read, real = [], text_encoder.H3TextEncoder.encode_entries
    monkeypatch.setattr(text_encoder.H3TextEncoder, "encode_entries", lambda self, entries, attend=None, **how: read.append(len(entries)) or real(self, entries, attend, **how))
    moved = clip(bench, reading=reading)
    assert any("the prompt was read" in str(note) for note in moved.notes), moved.notes
    assert not same(plain, moved)
    assert same(plain, clip(bench))
    assert max(read) >= 2 * read[-1] if reading != "at_once" else read == [read[-1]] * 3


def test_a_second_reading_keeps_the_rows_of_one(bench):
    clip(bench)
    model, text = bench.model(), "a red fox runs over the snow"
    picture = torch.rand(1, 64, 64, 3)
    for images in ([], [picture]):
        once = model.text_encoder.encode(model.tokenizer, text, images=images)
        twice = model.text_encoder.encode(model.tokenizer, text, images=images, between="\n")
        n = len(model.tokenizer.encode_text(text))
        assert once.embeds.shape == twice.embeds.shape and torch.equal(once.token_tags, twice.token_tags)
        assert torch.allclose(once.embeds[:, :-n], twice.embeds[:, :-n], atol=1e-4)               # what stands before the prompt is read as ever
        assert not torch.allclose(once.embeds[:, -n:], twice.embeds[:, -n:], atol=1e-3)
        assert once.plain is None and torch.allclose(once.embeds, twice.plain, atol=1e-4)
        if not images:
            assert torch.allclose(once.embeds[:, 0], twice.embeds[:, 0], atol=1e-4)                   # the anchor row stays
        # An early word knows the end of the prompt only in the second reading.
        other = text[:-4] + "sand"
        changed = [(model.text_encoder.encode(model.tokenizer, other, images=images, between=between).embeds[0, 1 - n] - e.embeds[0, 1 - n]).abs().max() for between, e in ((None, once), ("\n", twice))]
        assert changed[0] < 1e-4 < 1e-3 < changed[1]
    empty = model.text_encoder.encode(model.tokenizer, "", between="x")
    assert empty.embeds.shape[1] == 1


def test_recall_keeps_lengths_pictures_and_broken_rows():
    words, picked, tags = torch.randn(1, 4, 8).bfloat16(), torch.randn(4, 8), torch.tensor([1, 0, 1, 1])
    picked[2, 0] = float("nan")
    out = text_reading.recall(words, picked, 0.5, tags)
    assert out.dtype == words.dtype and out.shape == words.shape
    assert torch.equal(out[0, 1], words[0, 1]) and torch.equal(out[0, 2], words[0, 2])
    assert not torch.equal(out[0, 0], words[0, 0])
    assert torch.allclose(out[0].float().norm(dim=-1), words[0].float().norm(dim=-1), rtol=0.02)
    assert torch.equal(text_reading.recall(words, torch.zeros(4, 8), 1.0), words)


def test_ratings_know_the_prompt_however_it_is_read(bench):
    kept = {}
    for reading in ("once", "imagine", "at_once"):
        got = bench.clip(bench.request({"text_reading": {"enabled": True, "reading": reading}, "ideas": {"enabled": True}}), job=reading).captures
        kept[reading] = got["ideas"]["cond"]
    assert kept["once"] == kept["imagine"] == kept["at_once"]


def test_all_words_at_once_opens_only_the_prompt(bench):
    clip(bench)
    model, picture = bench.model(), torch.rand(1, 64, 64, 3)
    read = lambda text, **how: model.text_encoder.encode(model.tokenizer, text, images=[picture], **how)
    text, other = "a red fox runs over the snow", "a red fox runs over the sand"
    n = len(model.tokenizer.encode_text(text))
    once, whole = read(text), read(text, at_once=True)
    assert torch.equal(whole.plain, once.embeds) and torch.equal(whole.token_tags, once.token_tags)
    assert torch.allclose(whole.embeds[:, :-n], once.embeds[:, :-n], atol=1e-4)
    assert (read(other, at_once=True).embeds[0, -n] - whole.embeds[0, -n]).abs().max() > 1e-3


@pytest.mark.parametrize("reading", ["twice", "imagine"])
def test_the_repeat_stamp_switch_reaches_the_model_and_leaves_no_trace(bench, reading):
    twice = clip(bench, reading=reading)
    clean = clip(bench, reading=reading, unstamp=True)
    assert any("stamp was removed" in str(note) for note in clean.notes) and not same(twice, clean)
    assert same(twice, clip(bench, reading=reading))
    for other in ({}, {"reading": "once"}, {"reading": "at_once"}):                        # nothing was repeated there
        assert same(clip(bench, **other), clip(bench, unstamp=True, **other))


def test_removing_the_stamp_leaves_what_differs_between_the_words(bench):
    clip(bench)
    model, text = bench.model(), "a red fox runs over the snow"
    n = len(model.tokenizer.encode_text(text))
    for images in ([], [torch.rand(1, 64, 64, 3)]):
        read = lambda **how: model.text_encoder.encode(model.tokenizer, text, images=images, between="x", **how)
        twice, clean = read(), read(unstamp=True)
        words = slice(-n + (not images), None)
        before, after = ((e.embeds - e.plain)[0].float() for e in (twice, clean))
        assert torch.allclose(after[words].mean(0), torch.zeros(after.shape[1]), atol=1e-3)
        assert torch.allclose(after[words], before[words] - before[words].mean(0), atol=1e-3)
        assert torch.equal(clean.embeds[:, :-n], twice.embeds[:, :-n]) and torch.equal(clean.plain, twice.plain)
        if not images:
            assert torch.equal(clean.embeds[:, 0], twice.embeds[:, 0])
    for short in ("", "fox"):
        assert torch.isfinite(model.text_encoder.encode(model.tokenizer, short, between="x", unstamp=True).embeds).all()
