"""The latent upscaler's statistics come from the main video VAE, never from the one that only decodes."""

import types


def test_only_the_main_vae_is_recorded_for_the_latent_statistics(monkeypatch):
    from core import latent_stats
    from modules.loaders.vae import nodes
    loader = next(v for v in vars(nodes).values() if isinstance(v, type) and hasattr(v, "_load") and hasattr(v, "execute"))
    main, decode = types.SimpleNamespace(name="main"), types.SimpleNamespace(name="decode")
    monkeypatch.setattr(loader, "_load", classmethod(lambda cls, name, dtype: main if name == "main.safetensors" else decode))
    recorded = []
    monkeypatch.setattr(latent_stats, "remember", lambda vae: recorded.append(vae.name))
    loader.execute("main.safetensors", "bf16", "other.safetensors")
    assert recorded == ["main"]
