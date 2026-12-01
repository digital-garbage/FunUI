"""The torch unpackers give what the `gguf` package's reference unpacker gives, on random blocks."""
import gguf
import numpy as np
import pytest
import torch

from backend import gguf_dequant as D


def random_blocks(kind, n, rng):
    per, size = D.LAYOUT[kind]
    raw = rng.integers(0, 256, size=(n, size), dtype=np.uint8)
    half = {"Q8_0": [0], "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q2_K": [80, 82], "Q3_K": [108],
            "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208]}[kind]
    for at in half:                                      # scales must be ordinary small numbers, not NaN or infinity
        raw[:, at:at + 2] = np.frombuffer(rng.uniform(-0.5, 0.5, n).astype(np.float16).tobytes(), dtype=np.uint8).reshape(n, 2)
    return raw


@pytest.mark.parametrize("kind", list(D.LAYOUT))
def test_torch_unpack_matches_the_reference(kind):
    raw = random_blocks(kind, 9, np.random.default_rng(1))
    want = gguf.quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, kind))
    got = D.dequantize(torch.from_numpy(raw), kind).numpy()
    assert got.shape == want.reshape(got.shape).shape
    np.testing.assert_allclose(got, want.reshape(got.shape), rtol=1e-5, atol=1e-6)
