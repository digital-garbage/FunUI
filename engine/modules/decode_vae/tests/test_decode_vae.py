"""The decode-only VAE is loaded once, kept apart from the model, and handed to the decode station."""

import pytest

torch = pytest.importorskip("torch")

from backend.hooks import RunHooks
from backend.memory import Memory
from backend.modules import ModuleRun
from backend.runner import JobContext, ModelCache
from engine.modules.decode_vae import server


class FakeModel:
    family = "h3"
    loads = 0

    def load_video_decoder(self, path):
        FakeModel.loads += 1
        return torch.nn.Linear(2, 2), {"kind": "sol_video", "path": str(path)}


def ctx(cache):
    c = JobContext("j", Memory(), torch.device("cpu"), torch.float32, None, None, None, extras=cache)
    c.model_file = lambda sha: f"/models/vae/{sha[:3]}.safetensors"
    return c


def test_the_picked_file_decodes_and_is_loaded_once():
    cache = ModelCache(Memory(), limit=2)
    for _ in range(2):
        station = {"video_decoder": None, "video_decoder_part": None}
        run = ModuleRun("decode_vae", {"file": "a" * 64}, RunHooks(), ctx(cache), model=FakeModel(), values=station)
        server.decode(run)
        assert station["video_decoder"][1]["path"].endswith("aaa.safetensors") and station["video_decoder_part"]
    assert FakeModel.loads == 1 and run.notes == ["aaa.safetensors decodes the finished video"]


def test_a_model_without_a_separate_decoder_is_told():
    run = ModuleRun("decode_vae", {"file": "a" * 64}, RunHooks(), ctx(ModelCache(Memory())), model=object(), values={})
    with pytest.raises(ValueError, match="no separate video decoder"):
        server.decode(run)
