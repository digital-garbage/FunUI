"""Sequence parallel over several cards gives the same numbers as one card running the blocks in order (CPU "cards")."""

import pytest
import torch

from engine.models.h3 import dit, parallel

HIDDEN, HEADS, HD, FFN, TDIM = 48, 6, 8, 64, 16


def make_blocks(n, seed=0):
    torch.manual_seed(seed)
    blocks = [dit.DiTBlock(HIDDEN, HEADS, HD, FFN, TDIM, 1e-6, 1e-6, dtype=torch.float32) for _ in range(n)]
    for blk in blocks:
        for p in blk.parameters():
            torch.nn.init.normal_(p, std=0.2)
    return blocks


def setup(s=23, seed=1):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(s, HIDDEN, generator=g)
    t_emb = torch.randn(2, TDIM, generator=g)                       # two timesteps -> mod rows 0..5
    per_token = torch.randint(0, 6, (7,), generator=g)
    segments = [(0, 5, 1), (5, 12, per_token), (12, s, 3)]
    half = HD // 4
    rope = (torch.randn(1, s, 1, half, generator=g), torch.randn(1, s, 1, half, generator=g))
    return h, t_emb, segments, rope


def sequential(blocks, h, t_emb, segments, rope, attend=None):
    x = h.clone()
    for i, blk in enumerate(blocks):
        info = {"heads": HEADS, "head_dim": HD, "block_index": i}
        x = blk(x, t_emb, segments, rope, attend, info)
    return x


@pytest.mark.parametrize("cards", [1, 2, 3, 4, 6])
def test_same_numbers_as_one_card(cards):
    blocks = make_blocks(3)
    h, t_emb, segments, rope = setup()
    want = sequential(blocks, h, t_emb, segments, rope)
    got = parallel.run_blocks([blocks] * cards, h, t_emb, segments, rope)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (got - want).abs().max()


def test_attention_hook_sees_its_heads_and_the_whole_sequence():
    blocks = make_blocks(2)
    h, t_emb, segments, rope = setup()
    seen = []

    def attend(q, k, v, info):
        seen.append((q.shape[1], q.shape[2], info["head_offset"], info["all_heads"]))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    parallel.run_blocks([blocks] * 4, h, t_emb, segments, rope, attend=attend)
    assert sorted({s[:2] for s in seen}) == [(1, 23), (2, 23)]       # 6 heads over 4 cards: 2, 2, 1, 1
    assert {s[3] for s in seen} == {HEADS}
    assert sorted({s[2] for s in seen}) == [0, 1, 2, 3, 4, 5][:0] + [0, 2, 4, 5]


def test_an_error_on_one_card_ends_the_step_for_all():
    blocks = make_blocks(2)
    h, t_emb, segments, rope = setup()

    def attend(q, k, v, info):
        if info["head_offset"] == 2:
            raise ValueError("boom")
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    with pytest.raises(ValueError, match="boom"):
        parallel.run_blocks([blocks] * 3, h, t_emb, segments, rope, attend=attend)


def test_more_cards_than_heads_is_refused():
    blocks = make_blocks(1)
    h, t_emb, segments, rope = setup()
    with pytest.raises(ValueError):
        parallel.run_blocks([blocks] * 7, h, t_emb, segments, rope)


def test_threads_keep_the_callers_grad_mode():
    blocks = make_blocks(1)
    h, t_emb, segments, rope = setup()
    with torch.no_grad():
        got = parallel.run_blocks([blocks] * 2, h, t_emb, segments, rope)
    assert not got.requires_grad


TINY = dict(hidden_size=48, num_layers=3, token_refiner_num_layers=1, num_attention_heads=3,
            attention_head_dim=16, ffn_hidden_size=64, latents_dim=8, audio_latents_dim=6, text_dim=24,
            timestep_input_dim=16, time_embed_hidden_size=24, time_embed_dim=20, rope_inv_freq_len=2)


def tiny_model(seed=0):
    model = dit.MiniMaxH3Model(**TINY)
    g = torch.Generator().manual_seed(seed)
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if name.endswith("inv_freq"):
            val = torch.rand(p.shape, generator=g) * 0.9 + 0.05
        elif "norm" in name:
            val = 1.0 + 0.1 * torch.randn(p.shape, generator=g)
        else:
            val = 0.15 * torch.randn(p.shape, generator=g)
        p.data = val.to(p.dtype)
    return model.requires_grad_(False).eval()


def step(model, sigma=0.7):
    g = torch.Generator().manual_seed(5)
    video = torch.randn(1, 8, 3, 4, 4, generator=g)
    audio = torch.randn(1, 6, 2, 5, generator=g)
    text = torch.randn(1, 4, 24, generator=g)
    with torch.no_grad():
        return model(video, audio, sigma, text)


def test_whole_model_step_matches_with_two_and_three_cards():
    from engine.models.h3 import cards
    model = tiny_model()
    want = step(model)
    for n in (2, 3):
        model.cards = cards.Cards(["cpu"] * n)
        got = step(model)
        assert model.cards.steps == 1, model.cards.notes
        for a, b in zip(want, got):
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_a_step_with_a_hook_on_the_blocks_stays_on_one_card():
    from engine.models.h3 import cards
    model = tiny_model()
    model.blocks[1].mlp.register_forward_hook(lambda m, i, o: o)
    model.cards = cards.Cards(["cpu", "cpu"])
    step(model)
    assert model.cards.steps == 0 and "hook" in model.cards.notes[0]


def _lora(model, seed, strength=1.0):
    from backend.hooks import Addition, WeightAdditions
    g = torch.Generator().manual_seed(seed)
    adds = WeightAdditions()
    for name in ("blocks.0.attn.qkv_proj", "blocks.1.mlp.fc1", "blocks.2.attn.out_proj"):
        layer = model.get_submodule(name)
        adds.add(layer, Addition(0.3 * torch.randn(4, layer.in_features, generator=g), 0.3 * torch.randn(layer.out_features, 4, generator=g), strength))
    return adds


def test_a_lora_beside_the_layers_runs_on_every_card_and_follows_a_change_of_job():
    from engine.models.h3 import cards
    model = tiny_model()
    model.cards = cards.Cards(["cpu", "cpu", "cpu"])
    for seed in (1, 2):                                                    # two jobs, each with its own LoRA
        adds = _lora(model, seed)
        model.cards, saved = None, model.cards
        want = step(model)
        model.cards = saved
        got = step(model)
        assert model.cards.steps == seed, model.cards.notes
        assert all("hook" not in n for n in model.cards.notes)
        for a, b in zip(want, got):
            assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()
        adds.detach()
    plain = step(model)                                                    # a job without it: the copies carry none
    model.cards, saved = None, model.cards
    want = step(model)
    model.cards = saved
    for a, b in zip(want, plain):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)


def test_copies_are_made_again_after_the_weights_change():
    from engine.models.h3 import cards
    model = tiny_model()
    model.cards = cards.Cards(["cpu", "cpu"])
    step(model)
    first = model.cards.copies
    step(model)
    assert model.cards.copies is first
    with torch.no_grad():
        model.blocks[0].mlp.fc1.weight.mul_(1.01)                          # a merge writes into the weights
    step(model)
    assert model.cards.copies is not first


def test_card_devices_follow_what_the_machine_has(monkeypatch):
    import types
    from engine.models.h3 import server
    cpu = types.SimpleNamespace(device=torch.device("cpu"))
    assert server.card_devices(cpu) == [torch.device("cpu")]
    gpu = types.SimpleNamespace(device=torch.device("cuda", 1))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert [d.index for d in server.card_devices(gpu)] == [1, 0, 2, 3]
    assert [d.index for d in server.card_devices(gpu, 2)] == [1, 0]
    assert [d.index for d in server.card_devices(gpu, 1)] == [1]


def test_notes_wait_for_a_job_and_are_sent_once():
    from engine.models.h3 import cards
    c = cards.Cards(["cpu", "cpu"])
    c.say("one")
    got = []
    c.sink = got.append
    c.flush()
    c.flush()
    c.say("two")
    assert got == ["one", "two"]


def test_a_card_without_room_takes_its_blocks_in_turns_and_gives_the_same_numbers():
    from engine.models.h3 import cards
    from backend.streaming import block_bytes
    model = tiny_model()
    want = step(model)
    one = block_bytes(model.blocks[0])
    model.cards = cards.Cards(["cpu", "cpu"], budgets=[None, 2 * one + 10])         # room for the blocks in flight and a few more
    got = step(model)
    assert model.cards.steps == 1, model.cards.notes
    sup = model.cards.supplies[1]
    assert sup is not None and sup.streamer.copies >= 1
    assert any("visit in turns" in n for n in model.cards.notes)
    for a, b in zip(want, got):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()
    again = step(model)                                                             # the second step reuses the set-up
    assert model.cards.steps == 2
    for a, b in zip(want, again):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)


def test_the_first_card_offloading_its_own_blocks_still_takes_part():
    from engine.models.h3 import cards
    from backend.streaming import Streamer
    model = tiny_model()
    want = step(model)
    streamer = Streamer(list(model.blocks), torch.device("cpu"), resident=[0])
    streamer.install()                                   # blocks 1 and 2 visit in turns, as the memory manager sets it up
    model.cards = cards.Cards(["cpu", "cpu", "cpu"])
    got = step(model)
    assert model.cards.steps == 1, model.cards.notes
    assert model.cards.supplies[0] is not None and model.cards.supplies[0].streamer.copies >= 1
    for a, b in zip(want, got):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()
    streamer.remove()


def test_a_card_that_cannot_hold_even_two_blocks_sits_the_job_out():
    from engine.models.h3 import cards
    model = tiny_model()
    model.cards = cards.Cards(["cpu", "cpu"], budgets=[None, 10])
    step(model)
    assert model.cards.steps == 0 and any("sits this job out" in n for n in model.cards.notes)


def test_the_other_cards_go_on_without_the_one_that_dropped_out():
    from engine.models.h3 import cards
    model = tiny_model()
    want = step(model)
    model.cards = cards.Cards(["cpu", "cpu", "cpu"], budgets=[None, 10, None])
    got = step(model)
    assert model.cards.steps == 1 and len(model.cards.active) == 2, model.cards.notes
    for a, b in zip(want, got):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)


def tiny_vae():
    from engine.models.h3 import vae as PV
    m = PV.MiniMaxH3VideoVAE(ch=32, ch_mult=(1, 1, 2, 2, 2, 2), num_res_blocks=2, tile_size=64, tile_overlap_min=32,
                             num_layers=2, decoder_kwargs=dict(heads=2, dim_head=16))
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for key, t in m.state_dict().items():
            if key.endswith("filter") or key.endswith("latents_std"):
                continue
            t.copy_(0.1 * torch.randn(t.shape, generator=g))
    return m.eval()


def test_the_decoder_tiles_on_two_cards_match_one_card():
    m = tiny_vae()
    z = torch.randn(1, 24, 5, 8, 10, generator=torch.Generator().manual_seed(4))      # 128 x 160 pixels: 2 x 3 tiles of 64
    with torch.no_grad():
        want = m.decode(z)
        assert m.spread([torch.device("cpu")] * 3)
        calls = []
        real = m._decode_across
        m._decode_across = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        got = m.decode(z)
    assert calls, "the tiles were not spread"
    assert torch.allclose(want, got, atol=1e-5), (want - got).abs().max()


def _row_lora(layer, span, seed=7):
    from backend.hooks import Addition
    g = torch.Generator().manual_seed(seed)
    a = Addition(0.3 * torch.randn(4, layer.in_features, generator=g), 0.3 * torch.randn(layer.out_features, 4, generator=g), 1.0)
    a.seq = span
    return a


def test_a_row_limited_addition_acts_on_a_stream_kept_as_rows_by_features():
    from backend.hooks import RowSpan, WeightAdditions
    blocks = make_blocks(1)
    layer = blocks[0].attn.qkv_proj
    x = torch.randn(10, layer.in_features)
    plain = layer(x)
    span = RowSpan()
    adds = WeightAdditions()
    adds.add(layer, _row_lora(layer, span))
    span.start, span.end = 3, 7
    got = layer(x)
    diff = (got - plain).abs().amax(dim=1)
    assert (diff[3:7] > 1e-6).all() and (diff[:3] == 0).all() and (diff[7:] == 0).all()
    span.start = None                                                      # no references this call: nothing added
    assert torch.equal(layer(x), plain)
    adds.detach()


def test_a_row_limited_addition_gives_the_same_numbers_on_several_cards():
    from backend.hooks import RowSpan, WeightAdditions
    blocks = make_blocks(2)
    h, t_emb, segments, rope = setup()
    span = RowSpan()
    adds = WeightAdditions()
    adds.add(blocks[0].attn.qkv_proj, _row_lora(blocks[0].attn.qkv_proj, span))
    adds.add(blocks[1].mlp.fc1, _row_lora(blocks[1].mlp.fc1, span, seed=8))
    span.start, span.end = 6, 17                                           # crosses the cut between two and three cards
    want = sequential(blocks, h, t_emb, segments, rope)
    base = sequential(make_blocks(2), h, t_emb, segments, rope)
    assert (want - base).abs().max() > 1e-4                                # the addition does something
    for cards in (2, 3, 4):
        got = parallel.run_blocks([blocks] * cards, h, t_emb, segments, rope)
        assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (cards, (got - want).abs().max())
    adds.detach()


def test_weights_made_under_inference_mode_can_be_copied_and_a_merge_makes_new_copies():
    from engine.models.h3 import cards
    from backend.hooks import WEIGHTS
    model = tiny_model()
    with torch.inference_mode():
        for p in model.parameters():
            p.data = p.data.clone()                                       # inference tensors, as a model loaded in inference mode has
    model.cards = cards.Cards(["cpu", "cpu"])
    step(model)
    first = model.cards.copies
    assert model.cards.steps == 1 and not model.cards.off, model.cards.notes
    step(model)
    assert model.cards.copies is first
    WEIGHTS["epoch"] += 1                                                 # a merge ran
    step(model)
    assert model.cards.copies is not first


def test_a_bigger_job_makes_the_copies_again_with_more_room_kept_for_the_work():
    from engine.models.h3 import cards
    from backend.streaming import block_bytes
    model = tiny_model()
    one = block_bytes(model.blocks[0])
    c = model.cards = cards.Cards(["cpu", "cpu"], budgets=[None, 100 * one])
    c.plan_for(1)
    step(model)
    first = c.copies
    assert c.supplies[1] is None and c.working == cards.RESERVE_BYTES
    c.plan_for(10 * cards.RESERVE_BYTES)                                   # a larger job needs more working room than the copies were planned with
    step(model)
    assert c.copies is not first and c.working > cards.RESERVE_BYTES


def test_a_failed_step_gives_the_blocks_back_and_says_how_much_each_card_has():
    from engine.models.h3 import cards
    from backend.streaming import block_bytes
    model = tiny_model()
    one = block_bytes(model.blocks[0])
    model.cards = cards.Cards(["cpu", "cpu"], budgets=[None, 2 * one + 10])
    real = parallel_run = cards.parallel.run_blocks
    cards.parallel.run_blocks = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        with pytest.raises(RuntimeError, match="boom"):
            step(model)
    finally:
        cards.parallel.run_blocks = real
    assert model.cards.supplies[1] is not None                               # the streaming set-up survived the error
    step(model)                                                              # and the next step runs
    assert model.cards.steps == 1


def test_an_attention_hook_not_made_for_several_cards_keeps_the_job_on_one():
    import types
    from engine.models.h3 import cards, server
    def hook(call, q, k, v, info):
        return call(q, k, v, info)
    hook.__module__ = "engine.modules.q_steer.server"
    hooks = types.SimpleNamespace(points={"attention": [hook]})
    why = server.cards_unsafe_attention(hooks)
    assert "q_steer" in why
    hook.__module__ = "engine.modules.sla.server"
    assert server.cards_unsafe_attention(hooks) == ""
    model = tiny_model()
    model.cards = cards.Cards(["cpu", "cpu"])
    model.cards.hold_back = why
    step(model)
    assert model.cards.steps == 0 and "q_steer" in model.cards.notes[0]



def test_sla_keeps_its_key_order_for_each_card(monkeypatch):
    import sys
    import types
    from engine.modules.sla import core
    calls = []
    fake = types.ModuleType("comfy_kitchen")
    fake.sol_attn = lambda q, k, v, **kw: (calls.append(k.shape), q)[1]
    monkeypatch.setitem(sys.modules, "comfy_kitchen", fake)
    cfg = {"references": "heavy", "method": "sol-attn", "tau": 1.2}
    state = {"order": None}
    S = 64 * 6
    q = torch.randn(1, S, 2, 128, dtype=torch.bfloat16)
    keep = ((0, 64), (192, 256))                                             # two separate runs: the keys are put in another order
    core._ck_attention(state, cfg, q, q, q, keep, (), 1.0, 0.5)
    assert isinstance(state["order"], dict) and list(state["order"]) == [q.device]
    first = state["order"][q.device]
    core._ck_attention(state, cfg, q, q, q, keep, (), 1.0, 0.5)
    assert state["order"][q.device] is first                                 # the same card finds its order again
    state["order"] = {torch.device("meta"): first}                           # an order another card made is never used here
    core._ck_attention(state, cfg, q, q, q, keep, (), 1.0, 0.5)
    assert q.device in state["order"] and state["order"][q.device] is not first


def test_h3_pins_denoising_and_decode_to_selected_card(monkeypatch):
    import types
    from engine.models.h3 import server
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    ctx = types.SimpleNamespace(device=torch.device("cuda", 2))
    for wanted in ("auto", 3):
        devices = []
        model = types.SimpleNamespace(denoiser=types.SimpleNamespace(cards=object()),
                                      video_vae=types.SimpleNamespace(spread=devices.extend))
        server._attach_cards(model, ctx, {"model": {"cards": wanted}})
        assert model.denoiser.cards is None
        assert devices == [ctx.device]
