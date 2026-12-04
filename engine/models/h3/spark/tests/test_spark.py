"""RoLA attention, the adapter reader and the role-switched LoRA, on small random tensors (CPU)."""

import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.models.h3.spark import adapter as A, rola as R
from engine.models.h3.spark.apply import RoleLora

D, H = 32, 3


def rope_for(s, half=8):
    ang = torch.rand(s, half) * 3
    return torch.cos(ang).reshape(1, s, 1, half), torch.sin(ang).reshape(1, s, 1, half)


def weights(gate_bias=0.0, d=D, h=H, seed=0):
    g = torch.Generator().manual_seed(seed)
    return R.RolaWeights(torch.randn(d, d, generator=g) * 0.2, torch.randn(d, d, generator=g) * 0.2,
                         torch.randn(1, d, generator=g) * 0.2, torch.full((h,), gate_bias))


def test_rotate_inverse_round_trip():
    x = torch.randn(1, H, 10, D)
    rope = rope_for(10)
    assert torch.allclose(R.rotate(R.rotate(x, rope), rope, inverse=True), x, atol=1e-5)


@pytest.mark.parametrize("n", [128, 150])
def test_sparse_with_every_block_kept_is_exact(n):
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(H, n, D, generator=g) for _ in range(3))
    fk, fv = torch.randn(H, 5, D, generator=g), torch.randn(H, 5, D, generator=g)
    got = R.sparse_rows(q, k, v, fk, fv, first=1, ratio=1.0, group=1)
    kk, vv = torch.cat([fk, k], 1), torch.cat([fv, v], 1)
    want = F.scaled_dot_product_attention(q[None], kk[None], vv[None])[0][:, 64:]
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-5)


def test_sparse_block_always_sees_itself():
    n = 64 * 6
    q = torch.zeros(1, n, D)
    k = torch.zeros(1, n, D)
    v = torch.zeros(1, n, D)
    for b in range(6):
        v[0, b * 64:(b + 1) * 64] = float(b + 1)
    # no signal for the router (all zero scores): only the forced own block plus one more can be kept
    got = R.sparse_rows(q, k, v, torch.zeros(1, 0, D), torch.zeros(1, 0, D), first=0, ratio=0.2, group=2)
    for b in range(6):
        row = got[0, b * 64, 0].item()
        assert row > 0 and row <= 6 and abs(row - (b + 1)) <= 5     # it attends its own block (value b+1) and one other


def layout(video_rows=384, text=4, frame=64):
    return types.SimpleNamespace(segments=[(0, text, "text"), (text, text + video_rows, "video")],
                                 signature=(text, video_rows // frame, 16, 16, 0))


def qkv(s, seed=3):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(1, H, s, D, generator=g) for _ in range(3))


def test_rola_with_closed_gate_and_all_blocks_is_exact_attention():
    lay = layout()
    s = 4 + 384
    q, k, v = qkv(s)
    rola = R.Rola({0: weights(gate_bias=-1e4)}, chunk_latents=1, dense_chunks=1, ratio=1.0)
    got = rola(q, k, v, {"block_index": 0, "layout": lay, "rope": rope_for(s)})
    assert torch.allclose(got, F.scaled_dot_product_attention(q, k, v), atol=1e-4)


def test_rola_open_gate_changes_only_the_sparse_rows():
    lay = layout()
    s = 4 + 384
    q, k, v = qkv(s)
    rola = R.Rola({0: weights(gate_bias=2.0)}, chunk_latents=1, dense_chunks=1, ratio=0.5)
    got = rola(q, k, v, {"block_index": 0, "layout": lay, "rope": rope_for(s)})
    want = F.scaled_dot_product_attention(q, k, v)
    cut = 4 + 64
    assert torch.allclose(got[:, :, :cut], want[:, :, :cut], atol=1e-5)          # text and the first chunk stay exact
    assert not torch.allclose(got[:, :, cut:], want[:, :, cut:], atol=1e-3)
    assert torch.isfinite(got).all()


def test_rola_leaves_blocks_without_weights_alone():
    lay = layout()
    s = 4 + 384
    q, k, v = qkv(s)
    got = R.Rola({0: weights()})(q, k, v, {"block_index": 5, "layout": lay, "rope": rope_for(s)})
    assert torch.allclose(got, F.scaled_dot_product_attention(q, k, v), atol=1e-6)


# --- the adapter file ------------------------------------------------------------------------------------------

def fake_archive(rank=4, hidden=8, inner=12, ffn=6, blocks=2):
    st = {}

    def pair(prefix, i, o, ctx=False):
        sfx = ".context" if ctx else ""
        st[f"base_model.model.{prefix}.lora_A{sfx}.weight"] = torch.randn(rank, i)
        st[f"base_model.model.{prefix}.lora_B{sfx}.weight"] = torch.randn(o, rank)

    for ctx in (False, True):
        for b in range(blocks):
            p = f"transformer_blocks.{b}"
            for n in ("to_q", "to_k", "to_v"):
                pair(f"{p}.attn.{n}", hidden, inner, ctx)
            pair(f"{p}.attn.to_out.0", inner, hidden, ctx)
            pair(f"{p}.ff.net.0.proj", hidden, ffn * 2, ctx)
            pair(f"{p}.ff.net.2", ffn, hidden, ctx)
            which = "rola_context" if ctx else "rola"
            for name, shape in (("proj_q.weight", (4, 4)), ("proj_k.weight", (4, 4)), ("gate_proj.weight", (1, 4)), ("gate_bias", (2,))):
                st[f"base_model.model.{p}.attn.{which}.{name}"] = torch.randn(*shape)
    meta = {"schema": A.SCHEMA, "rank": rank, "alpha": rank * 2, "rola": {"config": {"topk_ratio": 0.1}}}
    return {"metadata": meta, "state": st}


class Tiny(nn.Module):
    def __init__(self, hidden=8, inner=12, ffn=6, blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            blk = nn.Module()
            blk.attn = nn.Module()
            blk.attn.qkv_proj = nn.Linear(hidden, inner * 3, bias=False)
            blk.attn.out_proj = nn.Linear(inner, hidden, bias=False)
            blk.mlp = nn.Module()
            blk.mlp.fc1 = nn.Linear(hidden, ffn * 2, bias=False)
            blk.mlp.fc2 = nn.Linear(ffn, hidden, bias=False)
            self.blocks.append(blk)


def test_adapter_parse_maps_names_and_swaps_the_mlp_halves():
    arc = fake_archive()
    ad = A.parse(arc, "x")
    assert ad.scale == 2.0
    assert set(ad.lora["main"]) == set(ad.lora["context"])
    assert set(ad.lora["main"]) == {f"blocks.{b}.{n}" for b in range(2) for n in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")}
    qkv_factors = ad.lora["main"]["blocks.0.attn.qkv_proj"]
    assert [f.qkv_index for f in qkv_factors] == [0, 1, 2]
    raw = arc["state"]["base_model.model.transformer_blocks.0.ff.net.0.proj.lora_B.weight"]
    fc1 = ad.lora["main"]["blocks.0.mlp.fc1"][0].b
    assert torch.equal(fc1[:6], raw[6:]) and torch.equal(fc1[6:], raw[:6])
    assert set(ad.rola["main"]) == {0, 1} and set(ad.rola["context"]) == {0, 1}
    A.verify(ad, Tiny())


def test_adapter_verify_refuses_another_model():
    ad = A.parse(fake_archive())
    with pytest.raises(ValueError, match="another H3"):
        A.verify(ad, Tiny(hidden=10))


def test_adapter_refuses_a_foreign_file_and_stray_keys():
    arc = fake_archive()
    arc["metadata"]["schema"] = "other"
    with pytest.raises(ValueError, match="Not a SparkStreamer"):
        A.parse(arc)
    arc = fake_archive()
    arc["state"]["base_model.model.foo"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Unexpected key"):
        A.parse(arc)


def test_role_lora_applies_the_active_role_only():
    arc = fake_archive()
    ad = A.parse(arc)
    model = Tiny()
    handles = []
    lora = RoleLora(ad, strength=0.5)
    assert lora.install(model, handles) == 8
    x = torch.randn(5, 8)
    lin = model.blocks[0].attn.qkv_proj
    base = F.linear(x, lin.weight)

    def expected(role):
        out = base.clone()
        for f in ad.lora[role]["blocks.0.attn.qkv_proj"]:
            out[:, f.qkv_index * 12:(f.qkv_index + 1) * 12] += F.linear(F.linear(x, f.a), f.b) * ad.scale * 0.5
        return out

    assert torch.allclose(lin(x), expected("main"), atol=1e-5)
    lora.role = "context"
    assert torch.allclose(lin(x), expected("context"), atol=1e-5)
    assert not torch.allclose(expected("main"), expected("context"))
    for h in handles:
        h.remove()
    assert torch.allclose(lin(x), base)


def test_rows_follow_their_role_when_the_hook_is_left_to_the_layout():
    ad = A.parse(fake_archive())
    model = Tiny()
    layout = types.SimpleNamespace(seq_len=6, segments=[(0, 1, "text"), (1, 3, "cond"), (3, 4, "cond_audio"), (4, 6, "video")])
    lora = RoleLora(ad, layout_of=lambda: layout)
    lora.role = None
    handles = []
    lora.install(model, handles)
    lin = model.blocks[0].mlp.fc2
    x = torch.randn(6, 6)
    got = lin(x)
    base = F.linear(x, lin.weight)

    def delta(role, rows):
        f = ad.lora[role]["blocks.0.mlp.fc2"][0]
        return F.linear(F.linear(x[rows], f.a), f.b) * ad.scale

    assert torch.allclose(got[0:1], base[0:1] + delta("main", slice(0, 1)), atol=1e-5)
    assert torch.allclose(got[1:4], base[1:4] + delta("context", slice(1, 4)), atol=1e-5)
    assert torch.allclose(got[4:6], base[4:6] + delta("main", slice(4, 6)), atol=1e-5)
