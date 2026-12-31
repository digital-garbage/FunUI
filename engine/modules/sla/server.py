"""SLA on the attention hook. One state per run: which step this is, whether it is dense, what the kernel kept."""

import logging
import time
from pathlib import Path

from backend.attention import needs_dense

from . import core, veda, vsa
from .sol_attn2 import kernels

log = logging.getLogger(__name__)


_SHOWN = {"comfy_kitchen": "compiled kernel", "triton": "Triton kernel", "sol-attn2": "NVIDIA's 4-bit kernel"}      # the saved value of the Engine setting, as the Log says it

def unavailable():
    if not (core.triton_available() or core.ck_available()):
        return "it needs an NVIDIA card with Triton, or the compiled kernel package"
    return None


def resolve(settings, notes, device=None):
    """The run's settings, with the same fallbacks v5 made (an engine that is not here gives way to the other)."""
    cfg = {"method": settings.get("method", "sla"), "engine": settings.get("engine", "comfy_kitchen"),
           "sparsity_ratio": float(settings.get("sparsity", 0.90)), "sparsity_start": float(settings.get("sparsity_start", 0.0)),
           "tau": float(settings.get("tau", 1.3)), "block_size": int(settings.get("block_size", 64)),
           "protect_audio": bool(settings.get("protect_audio", True)), "min_seq_len": int(settings.get("min_seq_len", 8192)),
           "dense_last_steps": int(settings.get("dense_last_steps", 0)), "references": settings.get("references", "off"),
           "tail": bool(settings.get("tail", False)), "stabilize_motion": bool(settings.get("stabilize_motion", False))}
    triton_ok, ck_ok = core.triton_available(), core.ck_available()
    if cfg["method"] == "sol-attn2":
        why = kernels.unavailable(device)
        if not why:
            cfg.update(engine="sol-attn2", sparsity_start=0.0)
        else:
            cfg["method"] = "sol-attn"
            notes.append(f"sol-attn2 cannot run here, sol-attn runs instead: {why}")
    if cfg["method"] == "veda":
        if not triton_ok and veda.STAND_IN is None:
            raise ValueError("Veda needs an NVIDIA card with Triton, as its attention kernel is Triton's; this backend has none. Switch SLA off or pick another method.")
        cfg.update(engine="veda", sparsity_start=0.0, references="off")
    elif cfg["method"] == "vsa":
        if vsa.ck_module() is None:
            raise ValueError("VSA needs the compiled kernel package (version 0.2.32 or newer), which this backend does not have. Pick another method or switch SLA off.")
        cfg.update(engine="comfy_kitchen", sparsity_start=0.0, references="off")
    elif cfg["method"] != "sol-attn2" and not (triton_ok or ck_ok):
        raise ValueError("SLA needs an NVIDIA card with Triton, or the compiled kernel package; this backend has neither. "
                         "Switch SLA off to run here.")
    if cfg["method"] != "sla":
        cfg["sparsity_start"] = 0.0
    if cfg["method"] in ("veda", "vsa", "sol-attn2"):
        pass
    elif cfg["engine"] == "comfy_kitchen" and not ck_ok:
        cfg["engine"] = "triton"
        notes.append("the compiled kernel package is not on the backend (needs version 0.2.32 or newer): the Triton kernel runs")
    elif cfg["engine"] == "triton" and not triton_ok:
        cfg["engine"] = "comfy_kitchen"
        notes.append("no Triton on the backend: the compiled kernel runs")
    if cfg["method"] == "sol-attn" and cfg["engine"] != "comfy_kitchen":
        if ck_ok:
            cfg["engine"] = "comfy_kitchen"
        else:
            cfg["method"] = "sla"
            notes.append("sol-attn needs the compiled kernel package (0.2.32 or newer), not on the backend: sla runs instead")
    cfg["dense_steps"], bad = core.parse_steps(settings.get("dense_steps", "1"))
    if bad:
        notes.append(f"full-attention steps: ignored {', '.join(bad)} (steps count from 1: '1' is the first, '1-2' the first two)")
    return cfg


def _engines() -> str:
    """What the backend has, for the run note: comfy-kitchen's version and whether its sol_attn runs here, and Triton."""
    from importlib import metadata
    try:
        ck = f"compiled kernel package {metadata.version('comfy-kitchen')}, sol_attn {'works' if core.ck_available() else 'not usable'}"
    except Exception:  # noqa: BLE001
        ck = "compiled kernel package not installed"
    return f"{ck}; Triton {'present' if core.triton_available() else 'missing'}"


def new_state():
    return {"calls": 0, "dense": 0, "seq": 0, "kept": 0, "blocks": 0, "pinned": 0, "failed": None, "layer": 0,
            "history": {}, "order": None, "sparsity": None, "dense_now": False, "dense_at": set(), "spans": None}


def sample(run) -> None:
    notes = []
    cfg = resolve(run.settings, notes, getattr(run.ctx, "device", None))
    for n in notes:
        run.note(n)
    hooks, st = run.hooks, new_state()
    rs = hooks.state

    def model_call(call, x, sigma, *rest):
        """Each model call: which step (counted from 1), dense or not, how sparse; layers count from 0 again."""
        step, n = rs.step + 1, max(1, rs.steps)
        last = cfg["dense_last_steps"]
        st["dense_now"] = (last > 0 and step > n - last) or (step - 1) in cfg["dense_steps"]
        if st["dense_now"]:
            st["dense_at"].add(step)
        st["sparsity"] = core.step_sparsity(cfg, step, n)
        st["layer"], st["spans"] = 0, None
        began = time.perf_counter()
        try:
            out = call(x, sigma, *rest)
            if getattr(x, "is_cuda", False):
                import torch
                torch.cuda.synchronize(x.device)
            took = time.perf_counter() - began
            st.setdefault("times", []).append((step, st["dense_now"], took))
            events, st["attn_events"] = st.get("attn_events") or [], []
            if events:
                attn = sum(a.elapsed_time(b) for a, b in events) / 1000.0
                st.setdefault("attn_share", []).append((attn, took))
            return out
        except Exception:
            st["history"].clear()                 # an out-of-memory must not leave the next try less room
            raise

    hooks.add("model_call", model_call)
    add_attention = hooks.add

    def add_attention(point, fn):
        """The attention hook, timed with CUDA events: how much of each model call the attention took (named in the note at the end)."""
        if point != "attention":
            return hooks.add(point, fn)

        def timed(call, q, k, v, info):
            import torch
            if not getattr(q, "is_cuda", False):
                return fn(call, q, k, v, info)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            out = fn(call, q, k, v, info)
            b.record()
            st.setdefault("attn_events", []).append((a, b))
            return out
        return hooks.add(point, timed)
    if cfg["method"] == "veda":
        bundle = _veda_bundle(run)
        st["veda"] = veda.new_veda()
        st["veda"]["kernel"] = "triton-int8" if veda.STAND_IN is None else "stand-in kernel"
        add_attention("attention", veda.make_attention(st, rs, bundle, cfg["min_seq_len"], attend=getattr(veda.STAND_IN, "attend", None)))
        hooks.add("step_after", lambda i, x, d: (veda.summary(run, st, cfg, bundle), attention_share_note(run, st)) if i + 1 >= rs.steps else None)
        run.note(f"on: veda, {veda.core.describe_bundle(bundle)}, trained budget {veda.core.describe_budget(bundle.generated)}, full attention on steps "
                 f"{core._runs(i + 1 for i in cfg['dense_steps']) or 'none'} and the last {cfg['dense_last_steps']}")
        return
    if cfg["method"] == "vsa":
        add_attention("attention", vsa.make_attention(st, cfg, rs, vsa.ck_module()))
        hooks.add("step_after", lambda i, x, d: (_vsa_summary(run, st, cfg, rs), attention_share_note(run, st)) if i + 1 >= rs.steps else None)
        run.note(f"on: vsa, keeps {1 - cfg['sparsity_ratio']:.0%} of the video cubes, the first {vsa.DENSE_SHARE:.0%} of the steps with normal attention")
        return
    add_attention("attention", make_attention(st, cfg, rs, getattr(run.ctx, "memory", None)))
    hooks.add("step_after", lambda i, x, d: _summary(run, st, cfg, rs) if i + 1 >= rs.steps else None)
    how = f"tau={cfg['tau']:.2f}" if cfg["method"] in ("sol-attn", "sol-attn2") else f"sparsity={cfg['sparsity_ratio']:.2f}"
    if cfg["method"] == "sla" and core.step_sparsity(cfg, 1, 2) != cfg["sparsity_ratio"]:
        how = f"sparsity={cfg['sparsity_start']:.2f} rising to {cfg['sparsity_ratio']:.2f}"
    asked = "" if cfg["engine"] == "sol-attn2" else f"asked for {_SHOWN.get(run.settings.get('engine', 'comfy_kitchen'), run.settings.get('engine'))}; "
    run.note(f"on: {cfg['method']} on {_SHOWN.get(cfg['engine'], cfg['engine'])} ({asked}{_engines()}), {how}, full attention on steps "
             f"{core._runs(i + 1 for i in cfg['dense_steps']) or 'none'} and the last {cfg['dense_last_steps']}")


def _veda_bundle(run):
    """The predictor file this run uses, read strictly."""
    sha = run.settings.get("veda_predictor") or ""
    if sha:
        path = Path(run.ctx.model_file(sha))
    else:
        path, why = veda.pick("")
        if path is None:
            raise ValueError(f"Veda: {why}.")
    try:
        return veda.core.load_bundle(str(path))
    except (veda.core.VedaError, OSError) as exc:
        raise ValueError(f"Veda: {exc}") from None


def _vsa_summary(run, st, cfg, rs):
    why = ", ".join(f"{n} {w}" for w, n in sorted((st.get("why") or {}).items()))
    if st["calls"] == 0:
        run.note(f"VSA never sparsified: {st['dense']} attention calls ran normally" + (f" ({why})" if why else ""))
    else:
        run.note(f"VSA: {st['calls']} sparse calls, {st['dense']} normal calls" + (f" ({why})" if why else ""))
    if st["failed"]:
        run.note(f"the VSA kernel failed once and that run went on with normal attention: {st['failed']}")


def attention_share_note(run, st):
    """"attention took 6.1 s of 9.4 s per model call (65%)": where the time of a step goes, whichever attention ran."""
    shares = st.get("attn_share") or []
    if shares:
        attn, total = sum(a for a, _t in shares) / len(shares), sum(t for _a, t in shares) / len(shares)
        run.note(f"attention took {attn:.1f} s of {total:.1f} s per model call on average ({attn / total:.0%}); the rest is the matrix products and small steps")


def _summary(run, st, cfg, rs):
    if st["calls"] == 0:
        why = ", ".join(f"{n} {w}" for w, n in sorted((st.get("why") or {}).items()))
        run.note(f"never sparsified: {st['dense']} attention calls ran dense" + (f" ({why})" if why else ""))
        log.info("SLA never sparsified: %d dense calls%s", st["dense"], f" ({why})" if why else "")
    else:
        real = 1.0 - st["kept"] / st["blocks"] if st["blocks"] else 0.0
        why = ", ".join(f"{n} {w}" for w, n in sorted((st.get("why") or {}).items()))
        if st.get("scored"):
            share = f"{1 - int(st['kept_real']) / st['scored']:.0%} of the key blocks skipped on average"
        else:
            share = f"{st['kept']}/{st['blocks']} key blocks kept in the last step ({real:.0%} skipped)"
        run.note(f"{st['calls']} sparse calls, {share}, {st['dense']} dense calls" + (f" ({why})" if why else ""))
        log.info("SLA: %s, %d sparse calls, %d dense calls%s", cfg["method"], st["calls"], st["dense"], f" ({why})" if why else "")
    attention_share_note(run, st)
    times = st.get("times") or []
    if times:                                  # step 1 often pays for kernel compiling and warm-up: it is named on its own
        rest = [t for _s, _d, t in times[1:]]
        run.note(f"seconds per model call: first {times[0][2]:.1f} s" +
                 (f", the other {len(rest)} average {sum(rest) / len(rest):.1f} s ({', '.join(f'{t:.1f}' for t in rest)})" if rest else ""))
    if st["failed"]:
        n = st.get("fail_steps", 1)
        run.note(f"the {_SHOWN.get(cfg['engine'], cfg['engine'])} failed {'once' if n == 1 else f'on {n} model calls'}, and the failed steps went on with full attention: {st['failed']}")
    st["history"].clear()


def make_attention(st, cfg, rs, memory=None):
    """attention(call, q, k, v, info): q, k, v [1, H, S, D]; the sparse kernel where it applies, else the rest."""
    import torch
    ok = (torch.bfloat16, torch.float16)
    blkq = cfg["block_size"]
    blkk = 64 if blkq == 128 else blkq            # 128x128 tiles do not fit sm_120's shared memory; 128x64 does
    heavy = cfg["references"] == "heavy"
    ref_keep = core._LIGHT_KEEP if cfg["references"] == "light" else None

    def attention(call, q, k, v, info):
        def dense():
            st["dense"] += 1
            return call(q, k, v, info)

        why = ("after the kernel failed" if st.get("off") else "on a step set to full attention" if st["dense_now"]
               else "in blocks another module needs whole" if needs_dense(info)
               else "of a shape or number format the kernel cannot take" if q.ndim != 4 or q.shape[-1] != core.H3_HEAD_DIM or q.dtype not in ok
               else f"shorter than {cfg['min_seq_len']} tokens" if q.shape[2] < cfg["min_seq_len"] else None)
        if why:
            reasons = st.setdefault("why", {})
            reasons[why] = reasons.get(why, 0) + 1
            return dense()
        try:
            return sparse(q, k, v, info)
        except torch.OutOfMemoryError:                       # one allocation that did not fit must not turn the rest of the run dense: end the enhancer, free the cache, once more
            mem = memory
            if callable(getattr(mem, "kill", None)):
                mem.kill()
            torch.cuda.empty_cache()
            st["layer"] -= 1                                  # the retry is the same layer, not the next
            try:
                return sparse(q, k, v, info)
            except Exception as exc:  # noqa: BLE001 -- the second try may fail in any way: full attention takes over
                st["fail_steps"] = st.get("fail_steps", 0) + 1
                st["failed"] = st["failed"] or (f"out of memory twice: {exc}" if isinstance(exc, torch.OutOfMemoryError)
                                else f"{type(exc).__name__} after an out-of-memory retry: {exc}")
                log.warning("SLA: the %s failed twice, this step went on with full attention", _SHOWN.get(cfg["engine"], cfg["engine"]))
                st["dense_now"] = True
                return dense()
        except Exception as exc:  # noqa: BLE001 -- a bad kernel must not end the run
            st["fail_steps"] = st.get("fail_steps", 0) + 1
            if st["failed"] is None:
                st["failed"] = f"{type(exc).__name__}: {exc}"
                log.warning("SLA: the %s failed, this step went on with full attention", _SHOWN.get(cfg["engine"], cfg["engine"]), exc_info=True)
            st["dense_now"] = True
            st["off"] = True                                  # a kernel that really failed is not tried again in this run
            return dense()

    def sparse(q, k, v, info):
        if True:
            B, H, S, D = q.shape
            topk = 1.0 - (cfg["sparsity_ratio"] if st["sparsity"] is None else st["sparsity"])
            layer = st["layer"]
            st["layer"] = layer + 1
            qb, kb, vb = (t if t.is_contiguous() else t.contiguous() for t in (x.transpose(1, 2) for x in (q, k, v)))
            if st["spans"] is None:
                tags = (rs.payload or {}).get("text_token_tags") if isinstance(rs.payload, dict) else None
                video, keep, refs = core.spans({"layout": info.get("layout"), "text_token_tags": tags})
                st["spans"] = (video, tuple(keep), tuple(refs))
            video, keep, refs = st["spans"]
            keep = tuple(keep if cfg["protect_audio"] else ()) + tuple(refs if heavy else ())
            if cfg["engine"] == "sol-attn2":
                exact = tuple(st["spans"][1] if cfg["protect_audio"] else ())
                out, blocks, pinned, kept_now, scored = core._sol2_attention(st, cfg, qb, kb, vb, exact, refs, heavy)
                held = st.get("kept_real")                      # counted on the card, read once at the end
                st["kept_real"] = kept_now if held is None else held.to(kept_now.device) + kept_now
                st["scored"] = st.get("scored", 0) + scored
                kept = blocks
            elif cfg["engine"] == "comfy_kitchen":
                out, blocks, pinned = core._ck_attention(st, cfg, qb, kb, vb, keep, refs, D ** -0.5, topk)
                kept = max(1, round(topk * blocks)) + pinned
            else:
                from .block_map import get_block_map
                from .kernel import block_sparse_attention
                stable = cfg["stabilize_motion"]
                # Block numbers mean something only in a sequence of the same shape: a prompt of another length (Ideas taking over, a
                # second pass) moves the picture, and a number past the end is a device-side assert on the card.
                held_as = (layer, S, video)
                lut, kept, history = get_block_map(qb, kb, topk, blkq, blkk, protect=keep, refs=() if heavy else refs,
                                                   ref_keep=ref_keep, prev=st["history"].get(held_as) if stable else None,
                                                   sticky_from=video, remember=stable)
                if stable:
                    held = st["history"].get(held_as)
                    if held is None or held.shape != history.shape:
                        held = st["history"][held_as] = torch.empty_like(history)
                    held.copy_(history)
                out = block_sparse_attention(qb, kb, vb, lut, kept, blkq, blkk)
                blocks = (S + blkk - 1) // blkk
                pinned = sum(b - a for a, b in core.block_ranges(keep, blkk, blocks))
            st["calls"] += 1
            st.update(seq=S, kept=min(int(kept), blocks), blocks=blocks, pinned=pinned)
            return out.transpose(1, 2)

    return attention
