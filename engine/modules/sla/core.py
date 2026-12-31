"""SLA helpers, ported from v5's sla_attention.py: block ranges, the steps that stay dense, which spans of H3's
packed sequence stay exact, the share skipped per step, and comfy-kitchen's sol_attn call."""

from contextlib import nullcontext as pause_malloc_graph

_LIGHT_KEEP = 0.15          # "light": each reference span keeps its best 15% of blocks for every query
_CK_BLOCK = 64              # sol_attn's fixed key block
H3_HEAD_DIM = 128


def _torch():
    import torch
    return torch


def triton_available():
    """CUDA and Triton: the kernel's ladder handles each architecture's shared-memory limit."""
    try:
        import torch
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return bool(torch.cuda.is_available())


def ck_available():
    """comfy-kitchen's sol_attn (comfy-kitchen >= 0.2.32) compiled for this GPU."""
    try:
        import comfy_kitchen as ck
        return bool(ck.sol_attn_is_available())
    except Exception:  # noqa: BLE001
        return False


def block_ranges(spans, blk, nk):
    """Token spans [(start, stop)] -> merged half-open key-block ranges, rounded outward."""
    out = []
    for a, b in sorted((min(nk, max(0, int(a)) // blk), min(nk, (int(b) + blk - 1) // blk)) for a, b in spans if b > a):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out

def minus(ranges, cut):
    """Block ranges with every block in `cut` taken out."""
    for c0, c1 in cut:
        ranges = [p for a, b in ranges for p in ((a, min(b, c0)), (max(a, c1), b)) if p[0] < p[1]]
    return ranges



def parse_steps(spec):
    """"1,3-4" -> {0, 2, 3}: steps as a person counts them (1 is the first) -> the sampler's 0-based
    indices. A token that is not such a number (0, a letter, past step 1000) is skipped and named."""
    steps, bad = set(), []
    for tok in str(spec or "").replace(" ", "").split(","):
        if not tok or tok == "0":          # blank, or "0": no dense steps (the tooltip and the commit say so)
            continue
        a, _, b = tok.partition("-")
        if a.isdigit() and (not b or b.isdigit()) and 1 <= min(int(a), int(b or a)) and max(int(a), int(b or a)) <= 1000:
            lo, hi = sorted((int(a), int(b or a)))
            steps.update(range(lo - 1, hi))
        else:
            bad.append(tok)
    return frozenset(steps), bad


def _runs(numbers):
    """[1, 2, 3, 6] -> "1-3, 6"."""
    out = []
    for n in sorted(numbers):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def spans(payload):
    """H3's packed layout -> (video start, spans to keep exact, visual reference spans).

    Exact: the language tokens and every audio stream (target, reference, conditioning) --
    audio is ~1% of the sequence, so plain top-k routinely drops all of it and the
    soundtrack degrades while the picture looks fine. Visual references (the vision tokens
    inside the text span, conditioning frames, reference images) stay sparse unless
    `references` asks otherwise. No layout: nothing is protected, rather than guessed at.
    """
    layout = payload.get("layout") if payload else None
    tags = payload.get("text_token_tags") if payload else None
    video, keep, refs = 0, [], []
    for seg in getattr(layout, "segments", ()) or ():
        if len(seg) != 3:
            continue
        a, b, kind = int(seg[0]), int(seg[1]), seg[2]
        if kind == "text":
            try:
                t = [int(x) for x in (tags.reshape(-1).tolist() if hasattr(tags, "reshape") else tags)]
            except TypeError:
                t = None
            if t is None or len(t) != b - a:          # untagged: all of it is language
                keep.append((a, b))
                continue
            i = 0
            for j in range(1, len(t) + 1):            # tag runs: 0 = a vision token, else language
                if j == len(t) or t[j] != t[i]:
                    (refs if t[i] == 0 else keep).append((a + i, a + j))
                    i = j
        elif kind in ("audio", "ref_audio", "cond_audio"):
            keep.append((a, b))
        elif kind in ("cond", "ref_img"):
            refs.append((a, b))
        elif kind == "video" and not video:
            video = a
    return video, keep, refs


def step_sparsity(cfg, step, n_steps):
    """The share of key blocks skipped on `step` (counted from 1). Falls back to the one fixed value; with a
    start below it, rises in a straight line from the start (first step) to `sparsity_ratio` (last), the way
    attention concentrates as denoising goes (GSRS, arXiv 2610.21129: dense early, sparser late)."""
    end, start = cfg["sparsity_ratio"], cfg["sparsity_start"]
    if not 0.0 < start < end or n_steps < 2:
        return end
    return start + (end - start) * min(1.0, max(0.0, (step - 1) / (n_steps - 1)))


def _mean_pool_torch(x, blk):
    """``(B, L, H, D)`` -> ``(B, H, ceil(L/blk), D)`` fp32, the mean over each block: the same numbers as the
    Triton pool in sla_block_map, in plain torch, so Light works without Triton."""
    import torch
    B, L, H, D = x.shape
    pad = (-L) % blk
    x = torch.nn.functional.pad(x.float().transpose(1, 2), (0, 0, 0, pad))      # (B, H, L+pad, D)
    counts = torch.nn.functional.pad(torch.ones(L, device=x.device), (0, pad)).reshape(1, 1, -1, blk, 1).sum(dim=3)
    return x.reshape(B, H, -1, blk, D).sum(dim=3) / counts      # the last, short block averages its real rows only


def _with_best_references(qb, kb, refs, pinned, nk):
    """`pinned` block ranges plus the best 15% of the blocks of each reference span, ranked by the average query."""
    torch = _torch()
    score = (_mean_pool_torch(qb, _CK_BLOCK).mean(dim=2, keepdim=True)
             @ (_mean_pool_torch(kb, _CK_BLOCK) - kb.mean(dim=1, dtype=torch.float32)[:, :, None, :]).transpose(-1, -2))
    score = score.mean(dim=(0, 1, 2))
    pinned = list(pinned)
    for a, b in minus(block_ranges(refs, _CK_BLOCK, nk), pinned):
        best = torch.topk(score[a:b], max(1, round(_LIGHT_KEEP * (b - a)))).indices + a
        pinned += [(i, i + 1) for i in best.tolist()]
    return block_ranges([(a * _CK_BLOCK, b * _CK_BLOCK) for a, b in pinned], _CK_BLOCK, nk)


def _ck_attention(state, cfg, qb, kb, vb, keep, refs, scale, topk_ratio):
    """comfy_kitchen's sol_attn: one 64-token key-block range (`sink_blocks`) is always exact. Attention
    does not care about key order, so when the protected blocks are not one run, K and V are put in an
    order where they are -- a copy per call, needed only then. -> (output, blocks, pinned)."""
    import comfy_kitchen as ck

    torch = _torch()
    S = kb.shape[1]
    nk = (S + _CK_BLOCK - 1) // _CK_BLOCK
    light = cfg["references"] == "light"
    orders = state["order"] if isinstance(state["order"], dict) else {}          # one order per card: its index tensor lives on the card that made it
    cached = orders.get(kb.device)
    if cached and cached[0] == S and cached[1] == keep and not light:
        _, _, idx, sink = cached
    else:
        pinned = block_ranges(keep, _CK_BLOCK, nk)
        if light:       # one set for every query here: ranked by the average query, not each one (Triton does that)
            pinned = _with_best_references(qb, kb, refs, pinned, nk)
        if len(pinned) <= 1:
            idx, sink = None, list(pinned[0]) if pinned else [0, 0]
        else:
            first = [i for a, b in pinned for i in range(a, b)]
            taken = set(first)
            blocks = first + [i for i in range(nk) if i not in taken]
            with pause_malloc_graph():
                idx = torch.cat([torch.arange(i * _CK_BLOCK, min(S, (i + 1) * _CK_BLOCK), device=kb.device)
                                 for i in blocks])
            sink = [0, len(first)]
        if not light:
            state["order"] = {**orders, kb.device: (S, keep, idx, sink)}
    if idx is not None:
        kb, vb = kb.index_select(1, idx), vb.index_select(1, idx)
    cast = qb.dtype != torch.bfloat16           # the compiled kernel takes bf16 only
    q, k, v = ((t.to(torch.bfloat16) if cast else t) for t in (qb, kb, vb))
    if cfg["method"] == "sol-attn":       # threshold routing: the pooled tail is part of the method
        out = ck.sol_attn(q, k, v, tau=cfg["tau"], scale=scale, sink_blocks=sink, sink_q=[0, 0])
    else:
        out = ck.sol_attn(q, k, v, scale=scale, sink_blocks=sink, sink_q=[0, 0],
                          topk_ratio=topk_ratio, tail=cfg["tail"])
    return (out.to(qb.dtype) if cast else out), nk, sink[1] - sink[0]


def _sol2_order(keep, more, tq, tk, device):
    """The tokens in an order that has the blocks of `keep` first, those of `more` after them and the rest behind -> (key order, query
    order, where each query went; all None when that is the order already), tokens of `keep`, tokens of both."""
    torch = _torch()
    nk = (tk + _CK_BLOCK - 1) // _CK_BLOCK
    exact = block_ranges(keep, _CK_BLOCK, nk)
    first = [i for a, b in exact for i in range(a, b)]
    second = [i for a, b in minus(block_ranges(more, _CK_BLOCK, nk), exact) for i in range(a, b)]
    size = lambda blocks: sum(min(tk, (i + 1) * _CK_BLOCK) - i * _CK_BLOCK for i in blocks)
    pinned = first + second
    if pinned == list(range(len(pinned))):
        return (None, None, None), size(first), size(pinned)
    taken = set(pinned)
    with pause_malloc_graph():
        keys = torch.cat([torch.arange(i * _CK_BLOCK, min(tk, (i + 1) * _CK_BLOCK)) for i in pinned + [i for i in range(nk) if i not in taken]])
        queries = keys[keys < tq]              # keys a hook added behind the model's own have no query
        return (keys.to(device), queries.to(device), torch.argsort(queries).to(device)), size(first), size(pinned)


def _sol2_attention(state, cfg, qb, kb, vb, keep, refs, exact_refs=False):
    """Sol-Attn2: what must stay exact (`keep`: the prompt and the sound) goes to the front of the sequence, because its kernel keeps
    one range at the start. Those tokens also ask with normal attention, as in NVIDIA's own use of it on H3: the 4-bit kernel answers
    for the picture only. -> (output, blocks, pinned, kept blocks as a tensor, blocks scored)."""
    from .sol_attn2 import kernels
    torch = _torch()
    tq, tk = qb.shape[1], kb.shape[1]
    nk = (tk + _CK_BLOCK - 1) // _CK_BLOCK
    if cfg["references"] == "light" and refs:
        more = [(a * _CK_BLOCK, b * _CK_BLOCK) for a, b in _with_best_references(qb, kb, refs, block_ranges(keep, _CK_BLOCK, nk), nk)]
        made = _sol2_order(keep, more, tq, tk, qb.device)
    else:
        more = tuple(refs) if exact_refs else ()
        orders = state["order"] if isinstance(state["order"], dict) else {}
        what = (tq, tk, tuple(keep), more)
        held = orders.get(qb.device)
        made = held[1] if held and held[0] == what else _sol2_order(keep, more, tq, tk, qb.device)
        state["order"] = {**orders, qb.device: (what, made)}
    (keys, queries, back), exact, pinned = made
    if keys is not None:
        qb, kb, vb = qb.index_select(1, queries), kb.index_select(1, keys), vb.index_select(1, keys)
    kind = qb.dtype
    q, k, v = (t.to(torch.bfloat16) for t in (qb, kb, vb))
    out, words = kernels.attention(q, k, v, cfg["tau"], prefix=pinned)
    exact = min(exact, tq)
    if exact:
        out[:, :exact] = torch.nn.functional.scaled_dot_product_attention(
            q[:, :exact].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    if back is not None:
        out = out.index_select(1, back)
    return out.to(kind), nk, (pinned + _CK_BLOCK - 1) // _CK_BLOCK, kernels.count_kept(words), words.shape[0] * words.shape[1] * nk
