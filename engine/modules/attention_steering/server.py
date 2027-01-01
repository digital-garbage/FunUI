"""Joint video query adjustment. The selected provider still computes attention."""
from collections import Counter

import torch

from core.terms import signature

from . import PHASES, MAX_RANGE, START, logit_limit, trajectory, blend
from .observe import compare
from . import context, correction, fast, forced, ltx, text_dials


def steer(q, k, layout, prompt, temporal, stats=None, limit=None):
    def skip(reason):
        if stats is not None:
            stats["skips"][reason] += 1
        return q

    if q.ndim != 4 or q.shape != k.shape or not (prompt or temporal):
        return skip("unsupported query/key shape or zero targets")
    spans = {kind: (a, b) for a, b, kind in (getattr(layout, "segments", None) or ())}
    signature = getattr(layout, "signature", None)
    if not signature or len(signature) != 5 or "text" not in spans or "video" not in spans:
        return skip("missing text/video layout")
    t, u = spans["text"]
    a, b = spans["video"]
    frames = signature[1]
    if frames < 2:
        return skip("fewer than two latent frames")
    if not 0 <= t < u <= a < b <= q.shape[2] or (b-a) % frames:
        return skip("invalid frame layout")

    # Work after RoPE. The two contrasts are mean text vs mean video logits,
    # and previous vs current logits at the same spatial token. Accumulate
    # centroids in float32 without widening the entire sequence.
    stride = (b-a) // frames
    scale = q.size(-1) ** .5
    p = (k[:, :, t:u].mean(2, True, dtype=torch.float32)
         - k[:, :, a:b].mean(2, True, dtype=torch.float32)) / scale
    pp = p.square().sum(-1, keepdim=True)
    key_norm = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax(2, keepdim=True).unsqueeze(-1)
    cap = (limit or logit_limit(prompt, temporal)) * scale / key_norm.clamp_min(1e-8)

    def plain():
        out, counts = q.clone(), []
        # Temporary float tensors of about four million elements (16 MB) apiece: smaller pieces mean thousands of tiny GPU calls every step.
        chunk = max(1, (1 << 22) // (q.shape[0] * q.shape[1] * q.shape[3]))
        for start in range(a + stride, b, chunk):
            end = min(b, start + chunk)
            d = (k[:, :, start-stride:end-stride].float() - k[:, :, start:end].float()) / scale
            out[:, :, start:end], counted = adjust(q[:, :, start:end], d, p, pp, cap, prompt, temporal, count=True)
            counts.append(counted)
        return out, torch.stack(counts).sum(0)

    def kernel():
        from . import kernels
        return kernels.steer(q, k, a + stride, b, stride, p, pp, cap, prompt, temporal)

    out, counts = fast.run("H3", q, kernel if fast.usable(q, k) else None, plain)
    if stats is not None:
        # Reduced on the card. Never synchronize a card per head or per block.
        stats["rows"].append((q.device, q.shape[0] * q.shape[1] * (b - a - stride), counts))
    return out


def adjust(original, d, p, pp, cap, prompt, temporal, count=False):
    """The changed rows; with `count`, also how many were [valid, bounded, applied]. kernels.py does these steps in one go on a card:
    a change here belongs there too."""
    x = original.float()
    # Minimum-norm joint solution. Skip ill-conditioned rows instead of
    # trading one target against the other.
    dd = d.square().sum(-1, keepdim=True)
    pd = (p*d).sum(-1, keepdim=True)
    det = pp*dd - pd.square()
    valid = (pp*dd > 1e-12) & (det > 1e-4*pp*dd)
    delta = ((prompt*dd - temporal*pd)*p + (temporal*pp - prompt*pd)*d) / torch.where(valid, det, 1.)
    candidate = (x + delta).to(original.dtype)
    actual = candidate.float() - x
    # Check after rounding to the provider's precision. Cauchy-Schwarz
    # bounds the change of any one scaled dot product by the per-trial logit limit.
    norm = actual.norm(dim=-1, keepdim=True)
    bounded = valid & (norm <= cap)
    ok = (bounded
          & (((actual*p).sum(-1, keepdim=True) - prompt).abs() <= .2*abs(prompt) + .001)
          & (((actual*d).sum(-1, keepdim=True) - temporal).abs() <= .2*abs(temporal) + .001))
    changed = torch.where(ok, candidate, original)
    if not count:
        return changed
    return changed, torch.stack([valid.sum(), bounded.sum(), (ok & (norm > 0)).sum()])


def sample(run):
    if (getattr(run, "values", None) or {}).get("sound_layers"):
        return ltx.sample(run)
    pushed = forced.amounts(getattr(run, "settings", None))
    if pushed:
        return forced.sample(run, *pushed)
    state = run.hooks.state
    learned = run.learned or {}
    prompt = float(learned.get("prompt", START[0]))
    temporal = float(learned.get("temporal", START[1]))
    if not (abs(prompt) <= MAX_RANGE and abs(temporal) <= MAX_RANGE):
        raise ValueError(f"Attention steering amounts must be within ±{MAX_RANGE}.")
    targets = f"prompt {prompt:+.4f}, temporal {temporal:+.4f}"
    interpretation = None
    if (getattr(run, "settings", None) or {}).get("interpret"):
        from .interpret_h3 import attach
        interpretation = attach(run, learned.get("interpretation"))
    adapter = None
    if (getattr(run, "settings", None) or {}).get("motion_adapter") and learned.get("motion_adapter"):
        from .motion_adapter import Motion
        adapter = Motion(run, learned["motion_adapter"])
        run.hooks.motion_adapter = adapter
    if not (prompt or temporal or interpretation or adapter):
        run.note(f"Steering skipped, {targets}, both targets zero")
        return
    gains = learned.get("gains", [1.] * 36)
    if len(gains) != 36 or any(g not in (0., .5, 1., 1.5) for g in gains):
        raise ValueError("Invalid attention block strengths")
    phases = tuple(learned.get("phases", PHASES[0]))
    if phases not in PHASES:
        raise ValueError("Invalid steering schedule")
    dials = text_dials.attach(run, learned.get("text_dials"))
    applied_phases = set()
    plan = learned.get("correction") or {}
    targets_k = set(plan.get("words", []))
    values = getattr(run, "values", None) or {}
    words = correction.spans(values, targets_k, plan.get("positions"))
    # Every token of a marked word that this prompt holds, relative to the text.
    marked = sorted({j for key, indices in words if key in targets_k for j in indices})
    if adapter or learned.get("reader_adapter"):
        from .adapter import freedom
        if marked and "adapter_start" in values:
            start = values["adapter_start"]
            values["adapter_protected"] = [j-start for j in marked if start <= j < values["prompt"].shape[1]]
        missed = min(3, max(0, int(learned.get("adapter_missed", 0))))
        values["adapter_scale"] = freedom(values.get("spoken", ""), missed)
        values["adapter_freedom"] = lambda text: freedom(text, missed)
    lean = (lambda p: max(p, 0.)) if marked else (lambda p: p)
    if marked:
        # Leaning away from the prompt would undo the marked words. Record the
        # amount that really runs, so the ratings credit the right one.
        prompt = lean(prompt)
        targets = f"prompt {prompt:+.4f}, temporal {temporal:+.4f}"
    raised_rows = []
    observed_correction = {}
    edits = context.condition(run, learned.get("directions", {}))

    joint = None
    recalled = False
    observed_gains = [-1.] * 36
    stats, ran = {"rows": [], "skips": Counter()}, fast.RAN.copy()
    blocks = []
    seen, steps = set(), set()
    reported = False
    failed = None
    samples = {}
    grids, motion = {}, {}

    def edit(q, k, v, info):
        nonlocal joint, prompt, temporal, targets, recalled
        bi = info.get("block_index", -1)
        if state.suggesting and state.steps > 0 and isinstance(bi, int) and 10 <= bi <= 45:
            # The second answer to a step is pushed as the first one was. Nothing is measured or counted on it.
            layout = info.get("layout")
            gain = gains[bi-10] * (phases[min(2, 3*state.step // state.steps)] if state.steps >= 3 else 1.)
            if gain:
                q = steer(q, k, layout, prompt*gain, temporal*gain)
            if marked and values.get("own_prompt", True) and correction.compatible(q, k, v, layout):
                spans = {kind: (a, b) for a, b, kind in layout.segments}
                k, _ = correction.reinforce(q, k, spans["text"], spans["video"], marked)
            return q, k, v
        if not state.probing and state.steps > 0 and isinstance(bi, int):
            seen.add(bi)
            checkpoints = (0, state.steps // 2, state.steps - 1)
            snapshot = not reported and state.steps >= 3 and state.step in checkpoints
            streaming = (interpretation or adapter) and "stream_chunk" in values
            measure = snapshot or (streaming and state.steps >= 3 and state.step in checkpoints)
            if measure and not getattr(state, "reading", False) and bi in trajectory.BLOCKS and (state.step, bi) not in motion:
                layout = info.get("layout")
                key = (state.step, v.device)
                if key not in grids:
                    grids[key] = trajectory.sites(layout, v.device, values["stream_chunk"][1] if streaming else 0)
                motion[state.step, bi] = trajectory.measure(v, grids[key])
            if 10 <= bi <= 45:
                steps.add(state.step)
                original = q
                layout = info.get("layout")
                if joint is None:
                    joint = (values.get("camera_key", 0), values.get("layout_key", 0))
                    recipe = learned.get("recipes", {}).get("%d/%d" % joint)
                    if recipe and len(recipe) == 2 and all(abs(x) <= MAX_RANGE for x in recipe):
                        mixed = blend((prompt, temporal), recipe)
                        mixed = lean(mixed[0]), mixed[1]
                        if max(map(abs, mixed)) >= .004:
                            prompt, temporal = mixed
                            targets = f"prompt {prompt:+.4f}, temporal {temporal:+.4f}"
                            recalled = True
                phase = min(2, 3*state.step // state.steps)
                gain = gains[bi-10] * (phases[phase] if state.steps >= 3 else 1.)
                if not gain:
                    observed_gains[bi-10] = 0.
                p, t = prompt*gain, temporal*gain
                # A zero gain disables the general query edit only. Keep the
                # original query as the measured path and as the correction baseline.
                observe = snapshot and bi == 10 and state.step not in samples
                correct = bi == 25 and state.step == state.steps//2 and not observed_correction
                # A timed prompt of a streamed clip has other words at these places.
                boost = marked and values.get("own_prompt", True)
                text = None
                if (observe or correct or boost) and correction.compatible(q, k, v, layout):
                    if observe:
                        samples[state.step] = compare(original, k, v, layout, p, t, adjust)
                    spans = {kind: (a, b) for a, b, kind in layout.segments}
                    tags = values.get("steered_tags", values.get("text_tags"))
                    if tags is not None and spans["text"][1]-spans["text"][0] == tags.numel():
                        text = spans["text"]
                    if correct:
                        # One fixed place keeps the measurements of different clips comparable.
                        if text and values.get("own_prompt", True):
                            correction.measure(original, k, text, spans["video"], words, observed_correction)
                        # The direction belongs to this block's own values, so it is applied only here.
                        v = correction.suppress(v, spans["video"], layout.signature[1:4], plan, observed_correction)
                if gain:
                    # Only the first chunk of a streamed clip is reported, so later ones count nothing.
                    q = steer(q, k, layout, p, t, None if reported else stats)
                    blocks.extend([(bi-10, phase)] * (len(stats["rows"])-len(blocks)))
                if boost and text:
                    # After steering, so the boost is checked against the queries the model uses.
                    k, count = correction.reinforce(q, k, text, spans["video"], marked)
                    if count is not None and not reported:
                        raised_rows.append(count)
        return q, k, v

    def attention(call, q, k, v, info):
        nonlocal failed
        if failed is None:
            try:
                q, k, v = edit(q, k, v, info)
            except Exception as exc:                 # noqa: BLE001 -- the clip is worth more than the steering
                failed = f"{type(exc).__name__}: {str(exc)[:200]}"
                run.note(f"Steering skipped, it stopped with an error: the rest of this clip runs without it and it is not learned from ({failed})")
        return call(q, k, v, info)

    staged, completed = [], []

    def capture_motion():
        tracks = sum(x is not None for x in motion.values())
        if tracks:
            # Preserve depth and time labels. Zero confidence denotes an unavailable sample.
            blank = torch.zeros_like(next(x for x in motion.values() if x is not None))
            order = [(step, block) for step in (0, state.steps // 2, state.steps - 1) for block in trajectory.BLOCKS]
            track = torch.stack([motion[key].cpu() if motion.get(key) is not None else blank.cpu() for key in order])
            track = track.reshape(3, len(trajectory.BLOCKS), *blank.shape).cpu()
            if torch.isfinite(track).all():
                if "stream_chunk" in values and (interpretation or adapter):
                    staged[:] = [track]
                else:
                    run.capture("motion_v1", track)
            else:
                tracks = 0
        return tracks

    if interpretation or adapter:
        commit_read, save_read = values.get("commit_read"), values.get("save_read")

        def commit():
            if commit_read:
                commit_read()
            if adapter:
                adapter.commit()
            completed.extend(staged)
            staged.clear()
            grids.clear()
            motion.clear()

        def save():
            if save_read:
                save_read()
            if adapter:
                adapter.save()
            if completed:
                # Four chronological windows for the whole clip, preserving the legacy shape.
                sequence = torch.cat(completed, dim=2)
                pooled = sequence.reshape(3, len(trajectory.BLOCKS), 4, len(completed), -1).float().mean(3)
                run.capture("motion_v1", pooled.half())

        values.update(commit_read=commit, save_read=save)

    def report(i, x, denoised):
        nonlocal reported
        if failed is not None or i != state.steps - 1:
            return
        if reported:
            if (interpretation or adapter) and "stream_chunk" in values and not state.reading and not state.probing:
                measured = interpretation and interpretation()
                if adapter:
                    adapter.report()
                if measured or adapter:
                    capture_motion()
            return
        reported = True
        raised = sum(int(torch.stack([c for c in raised_rows if c.device == device]).sum())
                     for device in {c.device for c in raised_rows})
        suppressed = int(observed_correction.pop("suppressed", 0))
        interpreted = interpretation() if interpretation else False
        motion_status = adapter.report() if adapter else ""
        if adapter and "stream_chunk" not in values:
            adapter.save()
        if not stats["rows"] and not (raised or suppressed or interpreted or adapter):
            why = ("no indexed sampling attention calls" if not seen else
                   f"no blocks in 10-45 (saw {min(seen)}-{max(seen)})")
            if stats["skips"]:
                why = ", ".join(stats["skips"])
            run.note(f"Steering skipped, {targets}, {why}")
            return
        groups = {}
        total = 0
        for block, (device, n, counts) in zip(blocks, stats["rows"]):
            groups.setdefault(device, []).append((block, counts))
            total += n
        valid = bounded = changed = 0
        for parts in groups.values():
            counts = torch.stack([c for _, c in parts]).cpu().tolist()
            for ((block, phase), _), (a, b, c) in zip(parts, counts):
                valid += a
                bounded += b
                changed += c
                if c:
                    observed_gains[block] = gains[block]
                    applied_phases.add(phase)
        active = changed or raised or suppressed or bool(interpreted) or bool(adapter and adapter.applied)
        status = "applied" if active else "skipped"
        if not changed and active:
            status += ", no query rows changed" if interpreted or adapter else ", only to the marked words or region"
        observed = sum(x is not None for x in samples.values())
        if changed and observed == 3:
            paths = torch.cat([samples[i].cpu() for i in sorted(samples)], dim=1)
            if torch.isfinite(paths).all():
                run.capture("paths_v1", paths)
            else:
                observed = 0
        tracks = capture_motion() if changed or interpreted or adapter else 0
        schedule = phases if state.steps >= 3 else PHASES[0]
        maximum = max(gains)*max(schedule)
        captured, eligible = values.get("semantic_coverage", (0, 0))
        semantic = learned.get("semantic_stats", {})
        run.note(f"Steering {status}, {targets}, {changed}/{total} query rows changed ({changed/max(total, 1):.1%}), "
                 f"{len(steps)}/{state.steps} steps{fast.said(ran)}, rejected by conditioning {total-valid}, "
                 f"cap {valid-bounded}, precision {bounded-changed}, path observations {observed}/3, "
                 f"motion samples {tracks}/18, maximum logit limit {logit_limit(prompt*maximum, temporal*maximum):.3f}, "
                 f"blocks changed {sum(g > 0 for g in observed_gains)}, stronger {observed_gains.count(1.5)}, "
                 f"disabled {observed_gains.count(0.)}, conditioning edits {edits}, joint recall {recalled}, phases {schedule}, "
                 f"semantic words {captured}/{eligible}, history {semantic.get('history', 0)}, "
                 f"opposing votes {semantic.get('supported', 0)}, contrast passed {semantic.get('passed', 0)}, "
                 f"marked words boosted in {len(raised_rows)} attention calls ({raised} head-token pairs), suppression {suppressed} video rows"
                 + (f", {dials[2]} {'/'.join(f'{x:+.2f}' for x in dials[0])}" if dials else "")
                 + (f", {interpreted}" if interpreted else "")
                 + (f", {motion_status}" if adapter else ""))
        if active:
            # With the prompt left out the model read the ideas, not the typed prompt: the rating is kept under the ideas.
            dropped = bool(values.get("prompt_dropped"))
            embeds = values.get("chunk_prompt" if dropped else "prompt")
            if not dropped and values.get("plain_prompt") is not None:
                embeds = values["plain_prompt"]
            if not values.get("timed_opening") and torch.is_tensor(embeds) and embeds.ndim >= 2:
                pooled = embeds.reshape(-1, embeds.shape[-1]).mean(0, dtype=torch.float32).half().cpu()
                if torch.isfinite(pooled).all():
                    run.capture("told_cond_v1" if dropped else "cond", pooled)      # "cond" is also remembered as the typed prompt's
            if dropped:
                run.note("Ideas left your prompt out: this clip's rating is kept under the ideas text")
                run.capture("prompt_dropped_v1", torch.ones(1, dtype=torch.uint8, device="cpu"))
                run.capture("terms_v1", torch.from_numpy(signature(values.get("ideas_told", "")).astype("int64")))
            if schedule != PHASES[0] or len(applied_phases) == 3:
                # -1 marks a phase that changed nothing, as in blocks_v1. The
                # learner skips such a schedule instead of reading it as neutral.
                run.capture("phases_v1", torch.tensor(
                    [g if i in applied_phases else -1. for i, g in enumerate(schedule)], device="cpu"))
            for name, tensor in observed_correction.items():
                run.capture(name, tensor)
            if dials and dials[1] in text_dials.READINGS:
                run.capture(text_dials.ROW, torch.tensor(dials[0], device="cpu"))
                run.capture(text_dials.READ, torch.tensor([text_dials.READINGS.index(dials[1])], dtype=torch.uint8, device="cpu"))
            context.match(run)
            context.visual(run, state, denoised)
            # Without a changed row no block setting was tried, not even a zero one.
            run.capture("blocks_v1", torch.tensor(observed_gains if changed else [-1.] * 36, device="cpu"))
            run.capture("joint_v1", torch.tensor(joint, dtype=torch.long, device="cpu"))
            # The clip is kept for its marks. Zero amounts tell the learner that only the marked words or region ran.
            run.capture("focus", torch.tensor([prompt, temporal] if changed else [0., 0.], device="cpu"))

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
