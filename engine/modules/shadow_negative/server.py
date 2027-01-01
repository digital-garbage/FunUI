"""Shadow negative as a block hook: the block is run twice (real stream, shadow stream with the negative text) with a NAG push between."""

import torch

from engine.models.h3 import dit as D


def nag_blend(pos, neg, scale, tau, alpha, eps=1e-6):
    """Push `pos` away from `neg`, norm-capped at `tau` x pos's own norm. scale 1 is a no-op; alpha blends guided (1) against untouched (0)."""
    s, a = float(scale), float(alpha)
    if s == 1.0 or a == 0.0:
        return pos
    guided = pos * s - neg * (s - 1.0)
    pos_norm = torch.linalg.vector_norm(pos.float(), ord=2, dim=1, keepdim=True)
    guided_norm = torch.linalg.vector_norm(guided.float(), ord=2, dim=1, keepdim=True)
    ratio = guided_norm / (pos_norm + eps)
    cap = torch.clamp(float(tau) / ratio.clamp_min(eps), max=1.0).to(guided.dtype)
    return guided * cap * a + pos * (1.0 - a)


def _tag_is(row, tag):
    if torch.is_tensor(row):
        return bool(((row % 3) == tag).all())
    return int(row) % 3 == tag


def presentation_plan(mod_segments, text_len):
    """(mod runs inside the text span, the user-prompt run) or (None, None). The LAST tag-1 run is the one the negative replaces."""
    runs = []
    for a, b, row in mod_segments:
        if a >= text_len:
            break
        if b > text_len:
            return None, None
        runs.append((a, b, row))
    text_runs = [r for r in runs if _tag_is(r[2], 1)]
    if not runs or not text_runs:
        return None, None
    return runs, text_runs[-1]


def _cut(rope, a, b):
    return rope[0][:, a:b], rope[1][:, a:b]


def _cat(parts):
    return torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 1)


def _negative_rope(dit, rope, start, n, text_len, like):
    stop = start + n
    if stop <= text_len:
        return _cut(rope, start, stop)
    pos = torch.zeros(n, 3, dtype=torch.float64)
    pos[:, 0] = torch.arange(start, stop, dtype=torch.float64)
    return D.rope_rotation(dit.rope_freqs(pos, like.device), like.dtype)


def forward(dit, blk, x, bs, neg_h, video_scale, audio_scale, tau, alpha):
    """-> (the block's output, the shadow stream after this block), or (None, why) when the layout cannot be proven."""
    layout, segs, rope, t_emb = bs["layout"], bs["mod_segments"], bs["rope"], bs["t_emb"]
    kinds = {kind: (a, b) for a, b, kind in layout.segments}
    text_len = kinds["text"][1] - kinds["text"][0] if "text" in kinds else None
    if text_len is None or "audio" not in kinds or "video" not in kinds:
        return None, "the prompt, sound or picture rows were not found"
    (audio_a, audio_b), (video_a, video_b) = kinds["audio"], kinds["video"]
    if audio_b != video_a or video_b != x.shape[0]:
        return None, "could not prove where the target audio and video rows are"
    runs, user_run = presentation_plan(segs, text_len)
    if runs is None:
        return None, "could not find the prompt inside the text span"

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)
    h_pos = D._mod_scale_shift(blk.norm1(x), shift_msa, scale_msa, segs)
    attn_pos = blk.attn(h_pos, rope, bs["attend"], bs["info"])

    text_row = user_run[2]
    neg_norm = D._mod_scale_shift(blk.norm1(neg_h), shift_msa, scale_msa, [(0, neg_h.shape[0], text_row)])
    neg_rope = _negative_rope(dit, rope, user_run[0], int(neg_norm.shape[0]), text_len, h_pos)
    neg_norm = neg_norm[:neg_rope[0].shape[1]]
    h_parts, r_parts, cursor, neg_a = [], [], 0, 0
    for a, b, row in runs:
        if (a, b) == user_run[:2]:
            neg_a = cursor
            h_parts.append(neg_norm)
            r_parts.append(neg_rope)
            cursor += neg_norm.shape[0]
        else:
            h_parts.append(h_pos[a:b])
            r_parts.append(_cut(rope, a, b))
            cursor += b - a
    neg_b, suffix = neg_a + neg_norm.shape[0], cursor
    h_parts.append(h_pos[text_len:video_b])
    r_parts.append(_cut(rope, text_len, video_b))
    attn_neg = blk.attn(torch.cat(h_parts, 0), _cat(r_parts), None, None)

    def shadow(a, b):
        return attn_neg[suffix + a - text_len:suffix + b - text_len]

    if video_scale != 1.0:
        attn_pos[video_a:video_b] = nag_blend(attn_pos[video_a:video_b], shadow(video_a, video_b), video_scale, tau, alpha)
    if audio_scale != 1.0:
        attn_pos[audio_a:audio_b] = nag_blend(attn_pos[audio_a:audio_b], shadow(audio_a, audio_b), audio_scale, tau, alpha)

    out = D._mod_gate(x.clone(), gate_msa, attn_pos, segs)
    h2 = D._mod_scale_shift(blk.norm2(out), shift_mlp, scale_mlp, segs)
    out = D._mod_gate(out, gate_mlp, blk.mlp(h2), segs)

    # The shadow stream goes through this block too, so the next block's push is against the negative at the same depth.
    n = neg_b - neg_a
    neg_x = neg_h[:n].clone()
    neg_x = D._mod_gate(neg_x, gate_msa, attn_neg[neg_a:neg_b], [(0, n, text_row)])
    neg2 = D._mod_scale_shift(blk.norm2(neg_x), shift_mlp, scale_mlp, [(0, n, text_row)])
    neg_x = D._mod_gate(neg_x, gate_mlp, blk.mlp(neg2), [(0, n, text_row)])
    return out, neg_x


def sample(run) -> None:
    s = run.settings
    video_scale, audio_scale = float(s.get("video_scale", 3.0)), float(s.get("audio_scale", 1.0))
    alpha, tau = float(s.get("alpha", 0.35)), float(s.get("tau", 2.5))
    if (video_scale == 1.0 and audio_scale == 1.0) or alpha == 0.0:
        run.note("nothing to do: both pushes are 1, or the mix is 0")
        return
    start, end = sorted((float(s.get("start", 0.0)), float(s.get("end", 0.6))))
    compose = bool(s.get("compose"))
    got = run.values["negative"]() if callable(run.values.get("negative")) else None
    if got is None:
        run.note("off: there is no negative prompt to push away from")
        return
    dit = run.model.denoiser
    state = run.hooks.state
    live = {"neg": None, "stream": None, "call": -1, "skipped": set(), "used": 0, "says": set()}

    def say(text):
        if text not in live["says"]:
            live["says"].add(text)
            run.note(text)

    def prepared(x):
        if live["neg"] is None or live["neg"].dtype != x.dtype or live["neg"].device != x.device:
            emb = got[0].to(device=x.device, dtype=getattr(dit, "dtype", None) or torch.float32)     # as the prompt's own is read
            live["neg"] = dit.preprocess_text_embeds(emb)[0].to(device=x.device, dtype=x.dtype)
        return live["neg"]

    def hook(inner, i, x):
        if i == 0:
            live["stream"] = None                           # a new model call: the shadow stream starts again at the first block, whatever happens to block 0
        if state.probing and not state.suggesting:
            return inner(x)
        progress = state.step / max(1, state.steps - 1)
        if not (start <= progress <= end):
            return inner(x)
        if compose:
            others = [h for h in run.hooks.blocks.get(None, []) if h is not hook] + list(run.hooks.blocks.get(i, []))
            if others:
                live["skipped"].add(i)
                return inner(x)
        bs = getattr(dit, "block_state", None)
        if bs is None:
            return inner(x)
        neg_h = live["stream"] if live["stream"] is not None else prepared(x)
        blk, made = dit.blocks[i], {}

        def own(*_args, **_kw):
            made["out"], made["rest"] = forward(dit, blk, x, bs, neg_h, video_scale, audio_scale, tau, alpha)
            return x if made["out"] is None else made["out"]

        blk.forward = own                                   # called as the block itself, so a memory manager's hooks on the block still run
        try:
            blk(x)
        finally:
            del blk.forward
        if made["out"] is None:
            say(f"skipped a block: {made['rest']}")
            return inner(x)
        live["stream"] = made["rest"]
        live["used"] += 1
        return made["out"]

    run.hooks.add("block", hook)
    note = f"picture {video_scale:g}, sound {audio_scale:g}, steps {start:.2f}-{end:.2f}"
    run.note(note + ("; skips blocks another feature uses" if compose else ""))
