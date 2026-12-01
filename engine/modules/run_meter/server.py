"""Run meter on the model's answer: grain across and over time, and settling, per step."""

import json
import time

import torch

SAME = 0.02                                          # a change in a number under this share is not called a change


def folder():
    from backend import datadir
    return datadir.path() / "run_meter"


def _rms(t):
    """Root mean square in float32, without a float copy of the whole tensor. A 0-d tensor on the same device."""
    return torch.linalg.vector_norm(t, dtype=torch.float32) / (t.numel() ** 0.5)


def measure(video, before=None):
    """(across, over_time, settle) of one picture [B, C, T, H, W] as 0-d tensors on its device. `over_time` is NaN for a
    single frame, `settle` NaN with no previous answer of the same shape."""
    v = video.detach()
    scale = _rms(v).clamp_min(1e-12)
    dx, dy = v[..., 1:] - v[..., :-1], v[..., 1:, :] - v[..., :-1, :]
    across = ((_rms(dx) ** 2 + _rms(dy) ** 2) / 2).sqrt() / scale
    nan = torch.full((), float("nan"), device=v.device)
    over = _rms(v[:, :, 1:] - v[:, :, :-1]) / scale if v.shape[2] > 1 else nan
    settle = _rms(v - before.to(device=v.device, dtype=v.dtype)) / scale if before is not None and before.shape == v.shape else nan
    return across, over, settle


def _value(t):
    x = float(t)
    return None if x != x else x


def _load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001 -- nothing saved yet, or unreadable: nothing to compare with
        return None


def _change(now, then):
    if now is None or then is None or then <= 0:
        return "n/a"
    r = now / then - 1.0
    return "same" if abs(r) < SAME else f"{r:+.0%}"


def report(rows, seed, previous):
    """The text for a finished run, and its summary. `rows` are the per-step dicts, in step order."""
    lines = []
    for r in rows:
        bits = [f"{r['h']}x{r['w']}", "grain " + (f"{r['across']:.3f}" if r["across"] is not None else "n/a") + " across"]
        if r["over_time"] is not None:
            bits.append(f"{r['over_time']:.3f} over time")
        bits.append("settling " + (f"{r['settle']:.3f}" if r["settle"] is not None else "n/a (first call at this size)"))
        lines.append(f"step {r['step'] + 1}/{r['total']}: " + ", ".join(bits))
    last = rows[-1]
    settles = [r["settle"] for r in rows if r["settle"] is not None]
    summary = {"seed": seed, "steps": last["total"], "size": [last["h"], last["w"]], "final": last,
               "settle_mean": sum(settles) / len(settles) if settles else None, "when": time.time()}
    if previous is None:
        lines.append("nothing saved to compare with yet")
    elif previous.get("seed") != seed or previous.get("steps") != summary["steps"] or previous.get("size") != summary["size"]:
        lines.append("previous run had another seed, step count or size: no comparison")
    else:
        was = previous["final"]
        lines.append("against the previous run of this seed: final grain across " + _change(last["across"], was["across"])
                     + ", over time " + _change(last["over_time"], was["over_time"])
                     + ", last settling " + _change(last["settle"], was["settle"]))
    return "\n".join(lines), summary


def sample(run) -> None:
    state = run.hooks.state
    rows, live = {}, {"before": None}

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing or state.step in rows:
            return out                                   # a probe, or a second call in the same step: the first one stands
        video = state.video_of(out)[0]
        before = live["before"]
        across, over, settle = measure(video, before[1] if before is not None and state.step >= before[0] else None)
        live["before"] = (state.step, video.detach())
        rows[state.step] = {"step": state.step, "total": state.steps, "h": int(video.shape[-2]), "w": int(video.shape[-1]),
                            "across": across, "over_time": over, "settle": settle}
        return out

    run.hooks.add("model_call", model_call)

    def finished(i, x, denoised):
        if i + 1 < state.steps:
            return
        done = [dict(r, **{k: _value(r[k]) for k in ("across", "over_time", "settle")}) for _s, r in sorted(rows.items())]
        live["before"] = None                           # latent-sized tensors must not outlive the run
        if not done:
            run.note("no step could be read (the model's answer holds no picture)")
            return
        seed = (state.payload or {}).get("seed") if isinstance(state.payload, dict) else None
        text, summary = report(done, int(seed) if isinstance(seed, (int, float)) else None, _load(folder() / "last.json"))
        run.note(text)
        try:
            folder().mkdir(parents=True, exist_ok=True)
            (folder() / "last.json").write_text(json.dumps(summary), encoding="utf-8")
        except OSError as exc:
            run.note(f"could not save this run for the next comparison: {exc}")

    run.hooks.add("step_after", finished)
