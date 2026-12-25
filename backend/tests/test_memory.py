"""The memory manager, with the CPU standing in for a small GPU (a fake free-memory reading)."""

import pytest

torch = pytest.importorskip("torch")

from backend.memory import Memory, OutOfMemory  # noqa: E402
from backend.streaming import plan_resident  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self, n=6, width=32):
        super().__init__()
        self.inp = torch.nn.Linear(width, width)
        self.blocks = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU())
                                          for _ in range(n))
        self.register_buffer("scale", torch.tensor(0.5))
        self.out = torch.nn.Linear(width, width)

    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = x + b(x)
        return self.out(x) * self.scale


def block_size(net):
    return sum(p.numel() * p.element_size() for p in net.blocks[0].parameters())


def test_plan_resident_keeps_room_for_blocks_in_flight():
    assert plan_resident([10] * 5, 100) == [0, 1, 2, 3, 4]
    assert plan_resident([10] * 5, 40) == [0, 1]            # 20 kept for the running and the incoming block
    assert plan_resident([10] * 5, 20) == []


def test_streamed_run_gives_the_same_result_and_restores_weights():
    torch.manual_seed(0)
    net = Net()
    x = torch.randn(3, 32)
    want = net(x)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    size = block_size(net)
    rest = sum(p.numel() * p.element_size() for n, p in net.named_parameters() if not n.startswith("blocks")) + 4
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True,
                 free_bytes=lambda d: rest + 4 * size)             # room for 2 resident + 2 in flight
    mem.register("dit", net, stream="blocks")
    with mem.use("dit") as m:
        got = m(x)
        got2 = m(x)
        streamer = mem.parts["dit"].streamer
        assert streamer is not None and streamer.streamed == [2, 3, 4, 5]
    assert torch.allclose(got, want, atol=0) and torch.allclose(got2, want, atol=0)
    assert "4 of 6 blocks" in mem.report.streamed[0]
    mem.release("dit")
    assert mem.parts["dit"].streamer is None
    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k])
    assert not any(h for b in net.blocks for h in b._forward_pre_hooks.values())   # hooks gone


def test_streaming_hooks_and_block_wrappers_together():
    """A chain of block hooks (as a feature module would add) still sees every block, streamed or not."""
    torch.manual_seed(1)
    net = Net(n=4)
    seen = []
    for i, b in enumerate(net.blocks):
        b.register_forward_hook(lambda m, a, o, i=i: seen.append((i, next(m.parameters()).data_ptr() != 0)))
    size = block_size(net)
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: 10_000 + 2 * size)
    mem.register("dit", net, stream="blocks")
    with mem.use("dit") as m:
        m(torch.randn(1, 32))
    assert [i for i, _ in seen] == [0, 1, 2, 3]


def test_too_little_room_is_a_sentence_not_a_crash():
    net = Net()
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: 100)
    mem.register("dit", net, stream="blocks")
    with pytest.raises(OutOfMemory, match="streaming its blocks"):
        with mem.use("dit"):
            pass
    assert mem.parts["dit"].users == 0


def test_stream_must_name_a_block_list():
    mem = Memory()
    with pytest.raises(ValueError):
        mem.register("x", Net(), stream="inp")
    with pytest.raises(ValueError):
        mem.register("y", Net(), stream="a.blocks")


def test_other_parts_leave_before_streaming_starts():
    """Room is made by sending unused parts home first; only then is streaming chosen."""
    torch.manual_seed(2)
    te, dit = Net(n=2), Net(n=4)
    size = sum(p.numel() * p.element_size() for p in dit.parameters()) + 4
    state = {"free": size + 1000}
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: state["free"])
    mem.register("te", te)
    mem.register("dit", dit, stream="blocks")
    with mem.use("te"):
        pass
    state["free"] = size - 200                            # te is on the device and takes room
    real_send = mem._send_home

    def send(part, force=False):
        real_send(part, force)
        state["free"] = size + 1000

    mem._send_home = send
    with mem.use("dit"):
        assert mem.parts["dit"].streamer is None           # it fit once te left
    assert "te" in mem.report.offloads


def test_send_home_points_back_at_the_home_tensors_without_copies():
    import torch
    from backend.memory import Memory
    m = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
    m.register_buffer("table", torch.arange(4.0))
    before = {n: t.data_ptr() for n, t in list(m.named_parameters()) + list(m.named_buffers())}
    mem = Memory(device="cpu", force_moves=True, free_bytes=lambda d: 1 << 40)
    mem.register("m", m)
    # stand-in for a trip to the GPU: every tensor replaced by a fresh copy
    for mod in m.modules():
        for k, p in mod._parameters.items():
            if p is not None:
                p.data = p.data.clone()
        for k, b in mod._buffers.items():
            if b is not None:
                mod._buffers[k] = b.clone()
    mem.parts["m"].on_device = True
    mem.release("m")
    after = {n: t.data_ptr() for n, t in list(m.named_parameters()) + list(m.named_buffers())}
    assert after == before


def test_bare_cuda_becomes_indexed(monkeypatch):
    """Tensors report cuda:0; a manager holding bare "cuda" failed every move on a real GPU."""
    from backend.memory import resolve_device
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert resolve_device("cuda") == torch.device("cuda", 0)
    assert resolve_device("cuda:1") == torch.device("cuda", 1)
    assert resolve_device("cpu") == torch.device("cpu")


def test_nested_block_list_streams_and_working_room_shrinks_residency():
    """A block list deeper in the part (a text encoder's model.layers) streams, and asking for more working room
    keeps fewer blocks resident."""
    from backend.memory import Memory

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Linear(4, 64)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(8)])

        def forward(self, x):
            x = self.embed(x)
            for layer in self.layers:
                x = layer(x)
            return x

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

        def forward(self, x):
            return self.model(x)

    torch.manual_seed(0)
    net = Outer()
    x = torch.randn(3, 4)
    want = net(x)
    block = 64 * 64 * 4 + 64 * 4
    free = {"bytes": 1 + 4 * 64 + 64 * 4 + 5 * block}
    mem = Memory(device="cpu", reserve_bytes=0, free_bytes=lambda d: free["bytes"], force_moves=True)
    mem.register("te", net, stream="model.layers")
    with mem.use("te", working_bytes=0) as m:
        assert torch.allclose(m(x), want)
    few = mem.report.streamed[-1]
    with pytest.raises(Exception):
        mem.register("bad", Outer(), stream="model.nothing")
    mem.release("te")
    with mem.use("te", working_bytes=2 * block) as m:
        assert torch.allclose(m(x), want)
    more = mem.report.streamed[-1]
    assert int(more.split(": ")[1].split()[0]) > int(few.split(": ")[1].split()[0])


def test_a_holder_outside_the_manager_gives_the_card_back_when_a_part_would_not_fit():
    net = Net()
    size = sum(p.numel() * p.element_size() for p in net.parameters())
    held = {"bytes": 10 * size}                              # what a loaded enhancer holds

    def free(_device):
        return 2 * size + (0 if held["bytes"] else 100 * size)
    asked = []

    def let_go():
        asked.append(1)
        held["bytes"] = 0
        return True
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=free)
    mem.add_yielder(let_go)
    mem.register("net", net)
    with mem.use("net", working_bytes=size):                 # 2 * size free is short of size + working_bytes + the weights streamed in turns
        pass
    assert asked, "the holder was never asked"
    assert not mem.report.streamed                           # with the card given back, the whole model fits and nothing streams


def test_a_holder_that_cannot_let_go_does_not_stop_the_run():
    net = Net()
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: 10 ** 9)
    mem.add_yielder(lambda: 1 / 0)
    mem.register("net", net)
    with mem.use("net"):
        pass


def test_a_settled_part_nobody_uses_gives_the_card_back_when_the_working_part_needs_room():
    big, work = Net(), Net()
    size = sum(p.numel() * p.element_size() for p in big.parameters())
    free = {"bytes": size}                                   # the card is full: one weight's worth is free

    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: free["bytes"])
    mem.register("idle", big)
    mem.register("work", work)
    mem.parts["idle"].settled, mem.parts["idle"].on_device = True, True       # the card is the idle part's home
    real = mem.unsettle

    def unsettle(part):
        real(part)
        free["bytes"] += size
    mem.unsettle = unsettle
    with mem.use("work", working_bytes=size * 2):
        pass
    assert not mem.parts["idle"].settled, "the idle part kept the card while the working one needed room"


def test_a_part_in_use_on_the_card_counts_against_settling(monkeypatch):
    import torch
    from backend.memory import Memory
    mem = Memory(torch.device("cpu"))
    mem.device = type("D", (), {"type": "cuda"})()
    monkeypatch.setattr(mem, "_total_bytes", lambda d: 24 << 30)
    a, b = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    mem.register("a", a); mem.register("b", b)
    mem.parts["a"].bytes, mem.parts["a"].on_device = 3 << 30, True
    mem.parts["b"].bytes, mem.parts["b"].on_device = 19 << 30, True
    idle = mem.can_settle("a", 3 << 30, 2 << 30)
    mem.parts["b"].users = 1
    assert mem.can_settle("a", 3 << 30, 2 << 30) == idle


@pytest.mark.parametrize("gives", (True, False))
def test_the_enhancer_goes_before_a_part_whose_only_copy_is_on_the_card(gives):
    size = sum(p.numel() * p.element_size() for p in Net().parameters())
    free, asked = {"bytes": 0}, []

    def let_go():
        asked.append(1)
        free["bytes"] += 100 * size * gives
        return gives
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: free["bytes"])
    mem.add_yielder(let_go)
    mem.register("denoiser", Net())
    mem.register("text", Net())
    part = mem.parts["denoiser"]
    part.settled, part.on_device = True, True
    real = mem.unsettle

    def unsettle(which):
        real(which)
        free["bytes"] += 100 * size
    mem.unsettle = unsettle
    with mem.use("text", working_bytes=size):
        pass
    assert asked and part.settled is gives


def test_as_little_as_is_enough_leaves_the_card():
    small, large, work = torch.nn.Linear(4, 4), torch.nn.Linear(64, 64), Net()
    free = {"bytes": 0}
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: free["bytes"])
    for name, module in (("large", large), ("small", small), ("work", work)):
        mem.register(name, module)
    for name in ("large", "small"):
        mem.parts[name].settled, mem.parts[name].on_device = True, True
    mem.parts["small"].last_used = 9.                        # used last, and still the one to go: it is enough
    real = mem.unsettle

    def unsettle(part):
        real(part)
        free["bytes"] += part.bytes
    mem.unsettle = unsettle
    mem._make_room(mem.parts["small"].bytes, keep="work")
    assert mem.parts["large"].settled and not mem.parts["small"].settled
    mem._make_room(mem.parts["small"].bytes + 1, keep="work")
    assert not mem.parts["large"].settled


def test_a_part_whose_blocks_a_run_moved_itself_is_brought_whole_the_next_time(monkeypatch):
    import backend.memory as memory
    net, moved = Net(), []
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: 1 << 40)
    mem.register("dit", net)
    monkeypatch.setattr(memory, "_move", lambda module, device: moved.append(module))
    with mem.use("dit") as m:
        mine = m.blocks[0][0].weight.data
        m.blocks[0][0].weight.data = mine.clone()          # block swap: this block came back from the card as a copy
        mem.take_back(m)
        assert not mem.parts["dit"].on_device and m.blocks[0][0].weight.data is not mine and torch.equal(m.blocks[0][0].weight, mine)
        assert m.blocks[0][0].weight.data.data_ptr() == mine.data_ptr(), "the copy is let go of: the file's own weight is used again"
    with mem.use("dit"):
        assert moved == [net, net], "all of it goes to the card again for the next run"


def test_room_for_a_language_model_takes_settled_parts_too():
    room, net = [0], Net()
    mem = Memory(device="cpu", reserve_bytes=0, force_moves=True, free_bytes=lambda d: room[0])
    part = mem.register("dit", net)
    part.on_device, part.settled = True, True
    mem.unsettle = lambda p: (setattr(p, "settled", False), room.__setitem__(0, 100))
    mem.free_for_outside(50)
    assert not part.settled and room[0] == 100


def test_pieces_that_stay_home_never_visit_the_card_and_need_no_room_there():
    net = Net()
    size = block_size(net)
    total = sum(p.numel() * p.element_size() for p in net.parameters()) + 4
    moved = []
    for i, block in enumerate(net.blocks):
        block.to = (lambda i, real: lambda *a, **k: (moved.append((i, str(a[0]))), real(*a, **k))[1])(i, block.to)
    free = {"now": total - 3 * size}
    mem = Memory(device="meta", reserve_bytes=0, force_moves=True, free_bytes=lambda d: free["now"])
    mem.register("dit", net)
    moved.clear()
    with mem.use("dit", working_bytes=0, stay=net.blocks[:3]) as m:
        assert [next(b.parameters()).device.type for b in m.blocks] == ["cpu"] * 3 + ["meta"] * 3
        assert m.inp.weight.device.type == m.scale.device.type == "meta"
    assert not any(i < 3 and to == "meta" for i, to in moved)
