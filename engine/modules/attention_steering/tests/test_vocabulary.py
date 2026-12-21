from types import SimpleNamespace

import numpy as np
import torch

from engine.modules.attention_steering import context, preferences, vocabulary


def observe(words, x, directions=None, seed=0):
    text = " ".join(words)
    ends = np.cumsum([len(word)+1 for word in words])-1
    offsets = [(int(end)-len(word), int(end)) for word, end in zip(words, ends)]
    values = dict(sampling_manifest={"seed": seed}, prompt=x, spoken=text, text_tags=torch.ones(len(words), dtype=torch.long),
                  prompt_offsets=lambda: (0, offsets))
    data = {}
    run = SimpleNamespace(values=values, capture=lambda k, v: data.update({k: v.numpy()}))
    edits = context.condition(run, directions or {})
    return values, data, edits


def test_long_prompt_and_strongest_four():
    words = ["tree"+chr(97+i//26)+chr(97+i%26) for i in range(300)]
    text = " ".join(words)
    rows = []
    for sign in (1, -1, 1, -1):
        x = torch.ones(1, len(words), 2)
        x[0, :, 1] = sign*torch.linspace(.1, 1., len(words))
        values, data, _ = observe(words, x)
        assert values["semantic_coverage"] == (128, 300)
        rows.append({"rows": data, "reward": sign})
    other = observe(words, x, seed=1)[1]["words_v2"]
    assert not np.array_equal(other, data["words_v2"])
    assert np.array_equal(other, observe(words, x, seed=1)[1]["words_v2"])
    stats = {}
    directions = preferences.semantics(rows, text, stats)
    assert stats == dict(history=128, supported=128, passed=128)
    assert len(directions) == 4
    assert not preferences.semantics(rows, "mountain valley")
    x = torch.ones(1, len(words), 2)
    values, _, edits = observe(words, x, directions)
    assert edits == 4
    changed = (values["steered_prompt"] != x).any(-1)[0].nonzero().flatten()
    assert changed.min() > 280 and changed.max() == 299


def test_mixed_history_recovers_original_channel_positions():
    key = next(iter(vocabulary.unique("forest")))
    rows = []
    for sign in (1, -1):
        x = torch.ones(1, 1, 5120)
        x[0, 0, :2560] *= sign
        _, data, _ = observe(["forest"], x)
        assert data["contexts_v2"].shape == (128, 1024)
        rows.append({"rows": data, "reward": sign})
        old = np.zeros((4, 5120), dtype=np.uint8)
        old[0] = (128 + 127*x[0, 0]).numpy()
        rows.append({"rows": dict(words_v1=np.array([key, 0, 0, 0]), contexts_v1=old), "reward": sign})
    directions = preferences.semantics(rows, "forest")
    x = torch.ones(1, 1, 5120)
    values, _, edits = observe(["forest"], x, directions)
    assert edits == 1
    delta = values["steered_prompt"]-x
    assert delta[0, 0, 2] > 0 and delta[0, 0, 0] == 0
    assert torch.isclose(delta.norm(), .015*x.norm())
