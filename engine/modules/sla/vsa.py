"""VSA (FastVideo's Video Sparse Attention) for the H3 weights trained for it, as a method of the SLA module.

Ported from ComfyUI's Model Sparse Attention (GPL-3, ComfyUI authors) with comfy-kitchen's `sol_attn` doing the sparse maths. The video's
tokens are put in 4x4x4 cubes of 64, every other segment (text, sound, references) in its own zero-padded tiles of 64. The cubes pick
their best partners (top share), the prefix tiles stay exact for every query, and the model's own `to_gate_compress` layers weigh a coarse
branch that is added to the sparse answer. The first 20% of the schedule stays with normal attention.
"""

import logging

import torch

from backend.attention import needs_dense

BLOCK = 64
CUBE = (4, 4, 4)
DENSE_SHARE = 0.2            # the first share of the steps runs normal attention
PLANS = 4

log = logging.getLogger(__name__)


def ck_module():
    """comfy-kitchen, or None. Its eager reference runs anywhere; a compiled kernel runs where there is one."""
    try:
        import comfy_kitchen as ck
        return ck if hasattr(ck, "sol_attn") else None
    except Exception:  # noqa: BLE001
        return None


def plan_of(layout, device):
    """Padded tile order for one layout: {"n", "n_prefix", "src" (padded row -> source row, -1 pad), "inv" (source row -> padded row), "block_len"}."""
    _text, latent_t, latent_h, latent_w, _audio = layout.signature
    grid = (int(latent_t), int(latent_h) // 2, int(latent_w) // 2)
    tiles, n_prefix = [], 0
    for a, b, kind in layout.segments:
        n = b - a
        if kind != "video":
            m = (n + BLOCK - 1) // BLOCK
            seg = torch.full((m * BLOCK,), -1, dtype=torch.int64, device=device)
            seg[:n] = torch.arange(a, b, device=device)
            tiles.append(seg.view(m, BLOCK))
            n_prefix += m
            continue
        if grid[0] * grid[1] * grid[2] != n:
            raise ValueError(f"VSA: the video segment of {n} rows does not match the latent grid {grid}")
        ct, ch, cw = CUBE
        pt, ph, pw = ((g + c - 1) // c * c for g, c in zip(grid, CUBE))
        padded = torch.full((pt, ph, pw), -1, dtype=torch.int64, device=device)
        padded[:grid[0], :grid[1], :grid[2]] = torch.arange(a, b, device=device).view(*grid)
        cubes = padded.view(pt // ct, ct, ph // ch, ch, pw // cw, cw).permute(0, 2, 4, 1, 3, 5).reshape(-1, BLOCK)
        order = torch.argsort((cubes < 0).to(torch.int8), dim=1, stable=True)
        tiles.append(torch.gather(cubes, 1, order))
    tiles = torch.cat(tiles)
    src = tiles.reshape(-1)
    live = src >= 0
    inv = torch.empty(layout.seq_len, dtype=torch.int64, device=device)
    inv[src[live]] = torch.nonzero(live).flatten()
    return {"n": int(src.numel()), "n_prefix": n_prefix, "src": src, "inv": inv, "block_len": (tiles >= 0).sum(1).to(torch.int32)}


def make_attention(st, cfg, rs, ck):
    """attention(call, q, k, v, info) for the hook: q, k, v [1, H, S, D]; VSA for the video's cubes, else the rest."""
    plans = {}
    keep = 1.0 - float(cfg["sparsity_ratio"])

    def attention(call, q, k, v, info):
        def dense(why):
            st["dense"] += 1
            st.setdefault("why", {}).setdefault(why, 0)
            st["why"][why] += 1
            return call(q, k, v, info)

        layout, attn = info.get("layout"), info.get("attn")
        if q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
            return dense("not H3's packed self-attention")
        if needs_dense(info):
            return dense("weighted words or a limited window")
        if q.shape[2] < cfg["min_seq_len"]:
            return dense("shorter than the shortest input sped up")
        if st["dense_now"] or rs.step < DENSE_SHARE * max(1, rs.steps):
            return dense("dense step")
        if layout is None or getattr(layout, "seq_len", None) != q.shape[2] or attn is None:
            return dense("no layout for this call")
        if st["failed"] is not None:
            return dense("kernel failed earlier")
        try:
            key = (tuple(layout.signature), tuple(layout.segments), str(q.device))
            plan = plans.get(key)
            if plan is None:
                while len(plans) >= PLANS:
                    del plans[next(iter(plans))]
                plan = plans[key] = plan_of(layout, q.device)
            src = plan["src"]
            live = (src >= 0).view(1, -1, 1, 1).to(q.dtype)
            pad = lambda t: t.transpose(1, 2)[:, src.clamp_min(0)] * live          # [1, n, H, D], dead rows zero
            extra = {}
            gate = getattr(attn, "to_gate_compress", None)
            if gate is not None:
                x = info["x"]
                xp = x[src.clamp_min(0)] * (src >= 0).unsqueeze(1).to(x.dtype)
                extra["coarse_gate"] = gate(xp).view(1, plan["n"], q.shape[1], q.shape[3])
            else:
                st["why"] = st.get("why", {})
                st["why"]["no coarse branch (the model was not trained for VSA)"] = st["why"].get("no coarse branch (the model was not trained for VSA)", 0) + 1
            n_prefix = plan["n_prefix"]
            out = ck.sol_attn(pad(q), pad(k), pad(v), tau=float(cfg["tau"]), topk_ratio=keep, sink_blocks=[0, n_prefix], sink_q=[0, n_prefix],
                              tail=False, block_len=plan["block_len"], **extra)
            st["calls"] += 1
            st["seq"] = q.shape[2]
            return out[:, plan["inv"]].to(q.dtype).transpose(1, 2)
        except Exception as exc:  # noqa: BLE001 -- a kernel that cannot take the call costs speed, not the run
            st["failed"] = f"{type(exc).__name__}: {exc}"
            log.warning("VSA failed, normal attention from here this run: %s", st["failed"], exc_info=True)
            return dense("kernel failed")

    return attention
