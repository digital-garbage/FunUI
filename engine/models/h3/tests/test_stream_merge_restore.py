"""A streamed denoiser that carried one job's merged LoRA gives the next job (no LoRA) the plain weights."""
# a streamed (partly offloaded) denoiser keeps its streamer across jobs. Job 1 merges a LoRA into the
# int8 blocks; job 2 asks for NO LoRA. _place_lora_weights takes the no-merge branch (merge_restore only, no send-home),
# so the rebuilt weights are written into blocks whose streamer still carries job 1's merged tensors as "home".
import types
import torch
from backend import quant
from backend.hooks import RunHooks, Addition
from backend.memory import Memory
from backend.runner import ModelCache
from engine.models.h3.server import _place_lora_weights

class Blk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = quant.int8_rot_from_linear(torch.nn.Linear(256, 256, bias=False, dtype=torch.float32), group=256)
    def forward(self, x):
        return self.lin(x)
class Net(torch.nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.blocks = torch.nn.ModuleList(Blk() for _ in range(n))
    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return x


def test_the_next_job_without_a_lora_gets_the_plain_weights():
    torch.manual_seed(0)
    def make():
        torch.manual_seed(0)
        return Net()

    x = torch.randn(3, 256)
    ref = make()(x).detach().clone()                    # no LoRA, fresh model: the answer job 2 must give

    model = make()
    blk_bytes = sum(t.numel() * t.element_size() for t in model.blocks[0].parameters()) + sum(b.numel() * b.element_size() for b in model.blocks[0].buffers())
    total = blk_bytes * 4
    free = int(blk_bytes * 2.6)                          # card room for about two blocks: the denoiser streams
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: free)
    cache = ModelCache(mem)
    name = cache.add("h3", model, {"dit": model}, stream={"dit": "blocks"})["dit"]
    state = model.__dict__.setdefault("merge_state", {})

    # job 1: a LoRA merged into every block
    hooks1 = RunHooks()
    for blk in model.blocks:
        hooks1.merges[blk.lin] = [Addition(torch.randn(4, 256) * 0.5, torch.randn(256, 4) * 0.5, 1.0)]
        hooks1.merge_key.append(("A", 1.0, "denoiser"))
    ctx1 = types.SimpleNamespace(cache=cache, memory=mem, device=torch.device("cpu"), hooks=hooks1, note=lambda *a: None)
    _place_lora_weights(ctx1, "h3", name, state)
    with mem.use(name):
        y1 = model(x).detach().clone()
    hooks1.close()
    part = mem.parts[name]
    assert part.streamer is not None

    # job 2: no LoRA
    hooks2 = RunHooks()
    ctx2 = types.SimpleNamespace(cache=cache, memory=mem, device=torch.device("cpu"), hooks=hooks2, note=lambda *a: None)
    _place_lora_weights(ctx2, "h3", name, state)
    with mem.use(name):
        y2 = model(x).detach().clone()
    hooks2.close()
    assert torch.allclose(y2, ref, atol=1e-5), float((y2 - ref).abs().max())


def test_a_part_left_on_the_card_by_a_stopped_run_goes_home_before_its_copies_are_taken_again():
    import types
    from backend.hooks import RunHooks
    sent = []
    part = types.SimpleNamespace(on_device=True, users=0)
    memory = types.SimpleNamespace(parts={"dit": part}, release=lambda name: (sent.append(name), setattr(part, "on_device", False)))
    ctx = types.SimpleNamespace(hooks=RunHooks(), memory=memory, cache=None, device="cpu")
    _place_lora_weights(ctx, "h3", "dit", {})
    _place_lora_weights(ctx, "h3", "dit", {})
    assert sent == ["dit"]


def test_a_picture_of_another_shape_is_said_to_be_stretched(tmp_path):
    import types
    from PIL import Image
    from engine.models.h3.server import _pictures
    Image.new("RGB", (80, 120)).save(tmp_path / "tall.png")
    Image.new("RGB", (160, 90)).save(tmp_path / "same.png")
    turned = Image.Exif()
    turned[0x0112] = 6
    Image.new("RGB", (90, 160)).save(tmp_path / "turned.jpg", exif=turned)
    notes = []
    ctx = types.SimpleNamespace(assets=types.SimpleNamespace(path=lambda sha: tmp_path / sha), note=lambda t, x: notes.append(x))
    media = lambda first, last: {"inputs": {"media": {"source_image": [{"sha256": first}], "last_image": [{"sha256": last}]}}}
    assert len(_pictures(media("same.png", "turned.jpg"), ctx, 160, 90)) == 2 and not notes
    _pictures(media("same.png", "tall.png"), ctx, 160, 90)
    assert len(notes) == 1 and "last frame is 80x120" in notes[0]


def test_a_model_whose_layers_could_not_all_be_made_is_loaded_again():
    """The card runs out in the middle of making the int8 layers: the half-made model is not kept for the next run."""
    import pytest
    from engine.models.h3.server import changing_weights, finish_lazy
    net = torch.nn.Module()
    net.blocks = torch.nn.ModuleList(torch.nn.Linear(256, 256, bias=False) for _ in range(3))
    quant.to_int8_rot(net, ["blocks.0", "blocks.1", "blocks.2"], 256, lazy=True)
    cache = ModelCache(Memory(device="cpu"))
    name = cache.add("h3", net, {"dit": net}, stream={"dit": "blocks"})["dit"]
    ctx = types.SimpleNamespace(cache=cache)
    real, made = quant.Int8RotLinear.build_from_source, []

    def full(self, *a):
        made.append(self)
        if len(made) == 2:
            raise torch.OutOfMemoryError("no room")
        return real(self, *a)
    quant.Int8RotLinear.build_from_source = full
    try:
        with pytest.raises(torch.OutOfMemoryError), changing_weights(ctx, "h3"):
            finish_lazy(net, None, cache.memory.parts[name])
    finally:
        quant.Int8RotLinear.build_from_source = real
    assert "h3" not in cache.items and name not in cache.memory.parts
