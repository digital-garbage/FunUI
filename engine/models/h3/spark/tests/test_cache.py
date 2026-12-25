"""The history cache on a tiny H3: a step that reads stored keys and values equals the full layout whose history rows are given those same keys and values."""

import types

import torch

from backend.hooks import RunHooks
from backend.sampling import steppers
from engine.models.h3.spark.cache import HistoryCache
from engine.models.h3.text_encoder import H3Conditioning
from engine.modules.block_map.tests.test_block_map import tiny_h3
from engine.modules.streaming.server import attention_with


def go(model, hooks, keyframes, seed=3):
    cond = H3Conditioning(torch.randn(1, 4, 48, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 1, 1, 1]))
    shapes = [torch.Size([1, 8, 5, 6, 6]), torch.Size([1, 6, 2, 28])]
    return model.denoise(cond, shapes, seed, torch.tensor([1.0, 0.0]), steppers.STEPPERS["euler"], hooks.stepper(), torch.device("cpu"),
                         state=hooks.state, run_hooks=hooks, keyframes=keyframes)


def history():
    g = torch.Generator().manual_seed(9)
    return [{"index": -17, "latent": torch.randn(1, 8, 5, 6, 6, generator=g), "audio_latent": torch.randn(1, 6, 2, 28, generator=g)}]


def test_a_cached_step_equals_the_full_layout_with_the_same_stored_keys_and_values():
    model = tiny_h3(blocks=2)
    cache = HistoryCache()
    run = types.SimpleNamespace(values={"history_cache": cache})
    hooks = RunHooks()
    hooks.add("attention", attention_with(run))
    cache.capturing = True
    go(model, hooks, history())                                  # the commit
    cache.capturing = False
    assert set(cache.blocks) == {0, 1} and cache.bytes() > 0
    cache.live = True
    cached = go(model, hooks, [])
    cache.live = False

    stored = dict(cache.blocks)
    ref_hooks = RunHooks()

    def replace(call, q, k, v, info=None):
        rows = HistoryCache.history_rows(info["layout"])
        k, v = k.clone(), v.clone()
        k[:, :, rows], v[:, :, rows] = stored[info["block_index"]]
        return call(q, k, v, info)
    ref_hooks.add("attention", replace)
    full = go(model, ref_hooks, history())
    assert torch.allclose(cached[0], full[0], atol=1e-4) and torch.allclose(cached[1], full[1], atol=1e-4)


def test_the_cache_follows_the_query_and_clears():
    cache = HistoryCache()
    cache.blocks[0] = (torch.ones(1, 2, 3, 4), torch.ones(1, 2, 3, 4))
    cache.live = True
    k, v = cache.extra({"block_index": 0}, torch.zeros(1, 2, 5, 4, dtype=torch.float64))
    assert k.dtype == torch.float64 and v.shape == (1, 2, 3, 4)
    assert cache.extra({"block_index": 7}, k) is None
    cache.clear()
    assert not cache.blocks and not cache.live
