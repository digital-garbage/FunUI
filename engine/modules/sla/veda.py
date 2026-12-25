"""Veda learned sparse attention on the SLA module's attention hook (method "veda").

Veda (Han, Yang, Hu, Mei, Jiang, Qi; MIT; arXiv 2605.30325), ported from Veda-on-ComfyUI: see veda_core.py for the method and
VEDA-NOTICE.txt for the licences. A small distilled predictor file says which 128-token tiles of the attention map matter, and a
Triton kernel computes only those. It meets q/k/v after the (LoRA-patched) projections, so LoRA, int8 and MXFP8 weights leave it
bf16 or fp16 q/k/v, which is what the predictor was trained on. Calls it does not take (the text refiner, short sequences, dense
steps, a head count the predictor was not made for) go to the normal attention, and the log says how many and why.
"""

import collections
import logging
from pathlib import Path

from backend.attention import needs_dense

from . import veda_core as core

log = logging.getLogger(__name__)
NAMED = ("auto", "")
STAND_IN = None                 # tests only: an object with .attend / .check standing in for the Triton kernel


def predictors() -> list:
    """The predictor files in the models/veda folder, by name."""
    from backend import system_routes
    return system_routes.files()


def pick(name, folder=None):
    """The predictor file's path, or (None, why). Blank or "auto": the T2VA file when it is there, else the first."""
    from backend import system_routes
    have, folder = predictors(), folder or system_routes.folder()
    if not have:
        return None, "no predictor file is in the Veda folder (the Veda predictor row in the app offers the download)"
    name = Path(str(name or "")).name
    if name in have:
        return folder / name, None
    if name not in NAMED:
        return None, f"the predictor {name} is not in the Veda folder"
    t2va = system_routes.MODELS[0]["file"]
    return folder / (t2va if t2va in have else have[0]), None


def new_veda():
    return {"stats": {}, "tiles": {}, "specs": {}, "plans": {}, "checked": {}, "why": collections.Counter(), "geometry": {},
            "step": None, "run": {"work": 0.0, "dense": 0.0}, "last": (1.0, 0), "kernel": "triton-int8"}


def _fold(veda):
    """The step that just ended: its work joins the run's totals (one read of the device per step), and its own kept share is what
    the summary reports."""
    stats = veda["stats"]
    if stats.get("dense"):
        veda["run"]["work"] += float(stats["work"])
        veda["run"]["dense"] += stats["dense"]
        veda["last"] = (float(stats["kept"]) / stats["pairs"] if stats.get("pairs") else 1.0, stats.get("global", 0))
    stats.clear()


def make_attention(st, rs, bundle, min_seq_len, attend=None):
    """attention(call, q, k, v, info) for the hook: q, k, v [1, H, S, D]; Veda's tiles where it applies, else the rest."""
    import torch
    veda, ok = st["veda"], (torch.bfloat16, torch.float16)

    def attention(call, q, k, v, info):
        def dense(why):
            st["dense"] += 1
            veda["why"][why] += 1
            return call(q, k, v, info)

        layout, layer = info.get("layout"), info.get("block_index")
        if q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
            return dense("not H3's packed self-attention")
        if needs_dense(info):
            return dense("weighted words or a limited window")
        if q.shape[2] < min_seq_len:
            return dense("shorter than the shortest input sped up")
        if layout is None or getattr(layout, "seq_len", None) != q.shape[2]:
            return dense("no layout for this call")
        if q.dtype not in ok:
            return dense(f"{q.dtype} q/k/v")
        if st["dense_now"]:
            return dense("dense step")
        if not isinstance(layer, int):
            layer = st["layer"]
        st["layer"] += 1
        if veda["step"] != rs.step:
            _fold(veda)
            veda["step"] = rs.step
        if layer >= bundle.layers:
            return dense("layer outside the predictor")
        if q.shape[1] != bundle.heads or q.shape[3] != bundle.dim:
            return dense(f"{q.shape[1]} heads of {q.shape[3]}, predictor has {bundle.heads} of {bundle.dim}")
        if st["failed"] is not None:
            return dense("kernel failed earlier")
        try:
            fn = attend
            if fn is None:
                from . import veda_kernel
                fn = veda_kernel.attend
                if str(q.device) not in veda["checked"]:
                    veda["checked"][str(q.device)] = veda_kernel.check(q.device)
                if veda["checked"][str(q.device)]:
                    raise RuntimeError(veda["checked"][str(q.device)])
            spec = veda["specs"].get(id(layout))
            if spec is None or spec[0] is not layout:
                spec = veda["specs"][id(layout)] = (layout, core.describe_layout(layout))
            spec = spec[1]
            plan = veda["plans"].get(spec[1][1])
            if plan is None:
                plan = veda["plans"][spec[1][1]] = core.choose_plan(bundle.plans, spec[1][1])
            out = core.attention(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), layer, spec, plan[0], bundle,
                                 (bundle.generated, bundle.reference), fn, veda["tiles"], veda["stats"])
            veda["geometry"][spec[1][1]] = plan[2]           # every size this run met, and the plan each got
            st["calls"] += 1
            st["seq"] = q.shape[2]
            return out.transpose(0, 1).unsqueeze(0)
        except Exception as exc:  # noqa: BLE001 -- a bad kernel costs speed, not the run
            st["failed"] = f"{exc.__class__.__name__}: {exc}"
            log.warning("Veda sparse attention failed, normal attention from here this run: %s", st["failed"], exc_info=True)
            return dense("kernel failed")

    return attention


def summary(run, st, cfg, bundle):
    """The run's one line, and the per-run caches let go."""
    veda, stats = st["veda"], st["veda"]["stats"]
    why = ", ".join(f"{n} {w}" for w, n in veda["why"].most_common())
    if st["calls"] == 0:
        run.note(f"Veda never sparsified: {st['dense']} attention calls ran normally" + (f" ({why})" if why else ""))
    else:
        _fold(veda)
        done = min(1.0, veda["run"]["work"] / veda["run"]["dense"]) if veda["run"]["dense"] else 0.0
        kept, pinned = veda["last"]
        sizes = "; ".join(f"{core.describe_grid(g)}, tile plan: {how}" for g, how in veda["geometry"].items())
        run.note(f"Veda {veda['kernel']}: {st['calls']} calls, {kept * 100:.1f}% of the video tile pairs kept in the last step, "
                 f"{pinned} global tiles exact, {st['dense']} normal calls" + (f" ({why})" if why else "")
                 + f", {done * 100:.1f}% of full attention computed, video {sizes}, {core.describe_bundle(bundle)}")
    if st["failed"]:
        run.note(f"the Veda kernel failed once and that run went on with normal attention: {st['failed']}")
    stats.clear()
    veda["run"].update(work=0.0, dense=0.0)
    veda["step"] = None
    veda["tiles"].clear()
    veda["geometry"].clear()
    veda["why"].clear()
    veda["specs"].clear()
