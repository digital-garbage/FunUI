"""Phrase probe on the model call: the visible pass reads attention mass per block, one masked pass per phrase measures the response."""

import numpy as np
import torch

from shared import blocks as B

MASKED_BIAS = -30.0
QUERY_SAMPLES = 32      # picture queries per block for the reading map
ROW_SAMPLES = 128       # picture rows per block kept from the visible pass for the response map


def phrases_of(placed):
    """Absolute key positions [(lo, hi)] of the placed phrases in prompt order, deduplicated; or []."""
    if not isinstance(placed, dict):
        return []
    try:
        base, length = int(placed.get("base") or 0), int(placed.get("length") or 0)
        return sorted({(base + int(a), base + int(b)) for a, b, *_ in placed.get("spans") or [] if int(b) > int(a) and base + int(b) <= length})
    except (TypeError, ValueError):
        return []


def sample(run) -> None:
    if not (run.learned or {}).get("record"):
        return
    state = run.hooks.state
    placed = run.values.get("placed")
    phrases = phrases_of(placed)
    if not phrases:
        run.note("recording is on but this run had no phrases to measure: put a (word:1.5) in the prompt and switch Prompt markup on")
        return
    live = {"mode": None, "read": {}, "response": {}, "visible": {}, "calls": 0}
    run.note(f"{len(phrases)} phrase(s): the reading map is free, the response map costs {len(phrases)} extra pass(es) per model call")

    def attention(call, q, k, v, info):
        mode = live["mode"]
        length = placed["length"]
        if mode is None or k.dim() != 4 or q.shape[2] != k.shape[2] or int(k.shape[2]) <= length:
            return call(q, k, v, info)
        seq = int(k.shape[2])
        if mode >= 0:
            lo, hi = phrases[mode]
            bias = torch.zeros(1, 1, 1, seq, device=k.device, dtype=k.dtype)
            bias[..., lo:hi] = MASKED_BIAS
            weighted = info.get("key_bias")
            return call(q, k, v, {**info, "key_bias": bias if weighted is None else bias + weighted})
        try:
            span = B.video_rows(state.payload)
            if span is not None:
                lo, hi = span
                idx = torch.linspace(lo, hi - 1, steps=min(QUERY_SAMPLES, hi - lo), device=k.device).long()
                qs = q[:, :, idx].float()
                scale = float(q.shape[-1]) ** -0.5
                mass = None
                for h in range(int(q.shape[1])):                    # per head: bounded memory
                    probs = ((qs[:, h] @ k[:, h].float().transpose(-1, -2)) * scale).softmax(dim=-1)
                    share = torch.stack([probs[..., a:b].sum(dim=-1).mean() for a, b in phrases])
                    mass = share if mass is None else mass + share
                mass = mass / float(q.shape[1])
                slot = live["read"].setdefault(info.get("block_index", 0), {})
                for i in range(len(phrases)):
                    slot.setdefault(i, []).append(mass[i].detach())
        except Exception:                                           # noqa: BLE001 -- a probe never costs the step
            pass
        return call(q, k, v, info)

    run.hooks.add("attention", attention)

    def block(inner, i, x):
        out = inner(x)
        mode = live["mode"]
        span = B.video_rows(state.payload)
        if mode is None or span is None or not torch.is_tensor(out):
            return out
        rows = out[span[0]:span[1]:max(1, (span[1] - span[0]) // ROW_SAMPLES)].detach()
        if mode < 0:
            live["visible"][i] = rows.to(torch.bfloat16)
        else:
            ref = live["visible"].get(i)
            if ref is not None and ref.shape == rows.shape:
                ref = ref.float()
                live["response"].setdefault(i, {}).setdefault(mode, []).append((rows.float() - ref).norm() / ref.norm().clamp(min=1e-8))
        return out

    run.hooks.add("block", block)

    def model_call(call, x, sigma, *rest):
        if state.probing:
            return call(x, sigma, *rest)
        live["mode"] = -1
        try:
            out = call(x, sigma, *rest)
        finally:
            live["mode"] = None
        live["calls"] += 1
        state.probing = True
        try:
            for i in range(len(phrases)):
                live["mode"] = i
                try:
                    call(x, sigma, *rest)
                except Exception as exc:                            # noqa: BLE001 -- the probe's own pass never costs the step
                    run.note(f"a masked pass failed ({type(exc).__name__}: {exc}); this phrase's response is not measured")
                finally:
                    live["mode"] = None
        finally:
            state.probing = False
        live["visible"] = {}
        return out

    run.hooks.add("model_call", model_call)

    def mean(d, b, i):
        vals = d.get(b, {}).get(i)
        return float(torch.stack(vals).float().mean().item()) if vals else float("nan")

    def report(i, x, denoised):
        if i + 1 < state.steps or not live["calls"]:
            return
        blocks = sorted(set(live["read"]) | set(live["response"]))
        maps = np.array([[[mean(live["read"], b, p) for b in blocks], [mean(live["response"], b, p) for b in blocks]] for p in range(len(phrases))], np.float32)
        run.capture("map", torch.from_numpy(maps))
        run.capture("blocks", torch.tensor(blocks, dtype=torch.float32))
        run.capture("tokens", torch.tensor([hi - lo for lo, hi in phrases], dtype=torch.float32))
        run.capture("calls", torch.tensor([live["calls"]], dtype=torch.float32))
        run.note(f"measured {len(phrases)} phrase(s) over {live['calls']} model call(s) at {len(blocks)} block(s)")

    run.hooks.add("step_after", report)
