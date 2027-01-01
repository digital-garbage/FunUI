"""Deterministic, bounded exploration of joint focus settings, local to a checkpoint."""
from client.taste import FOCUS_ROWS
from . import ID, MAX_RANGE, START, TRIALS, explorer, continuous, ltx_learn, preferences, policy, text_dials, PHASES

KEEP = FOCUS_ROWS

KIND = ID
REQUIRED_CAPTURE = "focus"


ASPECTS = ("motion", "composition", "quality", "variability")


def feedback(row):
    """A detailed verdict approves every aspect that was left on Good."""
    faults = row.get("faults")
    if not faults and row.get("axis"):
        faults = {"quality" if row["axis"] == "image" else "composition": "wrong"}
    if not faults:
        return (int(row["reward"] > 0),) * 4
    return tuple(int(axis not in faults) for axis in ASPECTS)


# A smaller step in the same direction lets us test repeatability after a like.
NEAR = {tuple(round(x * .85, 4) for x in trial): trial for trial in TRIALS}


def choose(rows, cond=None, *, matched=False):
    # Refit from the rated records so changing or clearing a vote is reversible.
    history, records = [], []
    for row in rows:
        pair = row["rows"].get("focus")
        if pair is None or pair.shape != (2,) or not row["reward"]:
            continue
        trial = tuple(round(float(x), 4) for x in pair)
        if any(trial) and all(abs(x) <= MAX_RANGE for x in trial):
            records.append(row)
            votes = feedback(row)
            # Variability controls exploration via the issue itself. A complaint
            # about repeatability must not also penalize an approved focus pair.
            history.append((trial, (1,)*4 if all(votes[:3]) else votes, row.get("faults") or {}))

    context, transfer, interval = explorer.evidence(records, history, cond)

    prior = explorer.path_prior(records, history, cond, TRIALS) if cond is not None else {}

    motion = explorer.motion_preferences(records, history) if matched else {}
    if matched:
        for pair, bonus in preferences.visual(records, history).items():
            motion[pair] = motion.get(pair, 0.) + bonus
    if len(history) >= 6 or any(t not in TRIALS and t not in NEAR for t, _, _ in history):
        return continuous.choose(history, context, transfer, interval, prior, NEAR, motion)

    # After repeated outright dislikes, revisit stale alternatives before
    # letting old wins dominate. A single complaint cannot reset the model.
    searching = len(history) >= 3 and not any(any(v) for _, v, _ in history[-3:])

    avoided = continuous.repeated_failures(history, context)

    def score(trial):
        prompt, temporal = trial
        wins, counts = [0.] * 4, [0.] * 4
        for age, ((p, t), votes, faults) in enumerate(reversed(history)):
            # Retain a long-term vote while letting a sustained reversal win.
            j = len(history) - 1 - age
            relevance = context[j] * (.05 + .95 * 2 ** (-age / 6))
            if trial == (p, t):
                weights = (1.,) * 4
            elif NEAR.get(trial, trial) == NEAR.get((p, t), (p, t)):
                weights = (.65,) * 4
            else:
                same_control = (p == prompt if faults.get("motion") == "wrong" else t == temporal)
                quality = (abs(p), abs(t)) == (abs(prompt), abs(temporal))
                weights = (.35 * same_control, .35 * (p == prompt), .2 * quality,
                           .2 * (abs(t) == abs(temporal)))
            for i, weight in enumerate(weights):
                weight *= relevance
                counts[i] += weight
                wins[i] += weight * votes[i]
            if trial == (p, t) and transfer[j]:
                extra = relevance * abs(transfer[j])
                counts[0] += extra
                wins[0] += extra * (transfer[j] > 0)
        estimates = [(win + 1) / (n + 2) for win, n in zip(wins, counts)]
        if len(history) >= 4 and (cond is not None or interval != 3):
            draws = explorer.thompson(history, trial, wins, counts)
            fraction = {1: .30, 3: .12, 6: .04}[interval]
            estimates = [e + fraction*(d-e) for e, d in zip(estimates, draws)]
        if trial in prior:
            estimates = [e + float(d) for e, d in zip(estimates, prior[trial])]
        balanced = .5 * min(estimates) + .5 * sum(estimates) / len(estimates)
        if interval != 3 and all(history[-1][1][:3]):
            # Reuse the direction when its only fault was inconsistency.
            # Repetition calls for a more distant move in the bounded grid.
            distance = sum(abs(a-b) for a, b in zip(trial, last)) / .24
            balanced += (.18 if interval == 1 else -.35) * distance
        if trial in avoided or NEAR.get(trial) in avoided:
            balanced -= .12
        return balanced + motion.get(NEAR.get(trial, trial), 0.)

    if not history:
        return START

    # Count trials since a least-sampled direction was tested. Reconstructing
    # the streak also works when the rolling history is full.
    visits = dict.fromkeys(TRIALS, 0)
    last_seen = dict.fromkeys(TRIALS, -1)
    streak = 0
    for i, (pair, _, _) in enumerate(history):
        base = NEAR.get(pair, pair)
        last_seen[base] = i
        streak = 0 if visits[base] == min(visits.values()) else streak + 1
        visits[base] += 1

    last = history[-1][0]
    if searching:
        return max(TRIALS, key=lambda t: (-last_seen[t], score(t)))
    # A prompt change gets a chance to recall a compatible result first.
    recall = context[-1] < .5 and max(context) >= .5
    if streak >= interval and not recall:
        candidates = [t for t in TRIALS if t != last]
        return max(candidates, key=lambda t: (-visits[t], score(t)))

    # Only test nearby strengths for directions that earned a full like.
    liked = {NEAR.get(t, t) for t, votes, _ in history if all(votes) or (interval == 6 and all(votes[:3]))}
    candidates = [*TRIALS, *(t for t, base in NEAR.items() if base in liked)]
    return max((t for t in candidates if t != last), key=score)


def missed(rows):
    """How many of the last clips of this prompt left out something it asked for."""
    return sum((r.get("faults") or {}).get("adherence") in ("missing", "both") for r in rows[-6:])


def prepare(run):
    settings = getattr(run, "settings", None) or {}
    if settings.get("force"):
        run.note("forced strength: set by hand, so your ratings are left aside and nothing is learned from this clip")
        return {}, {}
    on_ltx = getattr(run, "family", "") == "ltx"
    rows = [r for r in run.taste.rows(KIND) if ltx_learn.fits(r) == on_ltx]      # one record, but amounts of one model mean nothing to the other
    from client.rating_context import matching
    # A run that drops the typed prompt is not matched by it: what its model will read is not known yet.
    text, cond = ("", None) if getattr(run, "ideas_only", False) else (run.prompt, run.cond)
    local = matching(rows, text, cond)
    from .adherence import corrections, grip
    correction = corrections(local)
    counts = len(rows), len(local)
    least = max(grip(local), .5 * grip(rows[-20:]))                 # clips of this prompt first, then how the model has been doing lately
    if on_ltx:
        plan = ltx_learn.prepare(run, rows, cond, least)
        if settings.get("reader_adapter") and not getattr(run, "ideas_only", False):
            from . import adapter
            plan["reader_adapter"] = adapter.prepare(run, .6, rows)
        if settings.get("motion_adapter"):
            from . import motion_adapter
            plan["motion_adapter"] = motion_adapter.prepare(run, rows)
        if settings.get("reader_adapter") or settings.get("motion_adapter"):
            plan["adapter_missed"] = missed(local)
        return plan, {}

    dials, taught = text_dials.choose(rows, cond, getattr(run, "reading", "once"))
    run.note(f"{taught} ratings of the text dials, " + ", ".join(f"{name} {x:+.2f}" for name, x in zip(text_dials.NAMES, dials)))

    def other_feedback(row):
        return set(row.get("faults") or {}) != {"adherence"}

    plan = {"text_dials": dials}
    all_local, all_rows = local, rows
    local = [r for r in local if other_feedback(r)]
    rows = [r for r in rows if other_feedback(r)]
    prompt, temporal = choose(local or rows, cond, matched=bool(local))
    gains = preferences.blocks(local or rows)
    approved = {}
    (prompt, temporal), phases, predictive, pairs = policy.select(
        local, (prompt, temporal), gains or [1.]*36, feedback, approved=approved)
    if least and least > prompt:
        run.note(f"Clips missed what their prompt asked for: pull to the prompt raised from {prompt:+.4f} to {least:+.4f}")
        prompt = least
        approved.clear()                                            # recipes of earlier clips would take part of it back
    run.note(f"Preference predictor {'active' if predictive else 'inactive'}, matched contrasts {pairs}")
    run.note(f"{counts[0]} model ratings, {counts[1]} matching, prompt {prompt:+.4f}, previous frame {temporal:+.4f}")
    plan.update(prompt=prompt, temporal=temporal)
    if settings.get("interpret") and not getattr(run, "ideas_only", False):
        from . import interpretation
        stats = {}
        plan["interpretation"], count = interpretation.choose(run, all_local, all_rows, stats=stats, plan=plan)
        plan["interpretation_stats"] = stats
        plan["interpretation_ratings"] = count
        strength, exploration = plan["interpretation"][:2]
        if settings.get("reader_adapter") and strength:
            from . import adapter
            plan["reader_adapter"] = adapter.prepare(run, exploration, all_rows)
        run.note(f"Learned interpretation from {count} ratings, strength {strength:.2f}, exploration {exploration:.2f}")
    if settings.get("reader_adapter") or settings.get("motion_adapter"):
        plan["adapter_missed"] = missed(all_local)
    if settings.get("motion_adapter"):
        from . import motion_adapter
        plan["motion_adapter"] = motion_adapter.prepare(run, all_rows)
    diagnostics = {}
    directions = preferences.semantics(local, text, diagnostics)
    for key in correction.get("words", []):
        directions.pop(str(key), None)
    if local:
        plan["semantic_stats"] = diagnostics
    if correction:
        plan["correction"] = correction
    for name, value in (("gains", gains), ("phases", phases if phases != PHASES[0] else None),
                        ("recipes", approved), ("directions", directions)):
        if value:
            plan[name] = value
    return plan, {}


def received(job_id, arrays, key=None):
    from . import adapter, motion_adapter
    if key and motion_adapter.ROW in arrays and motion_adapter.SCOPE in arrays:
        from client import taste
        names = (motion_adapter.ROW, motion_adapter.SCOPE, motion_adapter.TRACK, motion_adapter.DEPTH)
        taste.capture(key, motion_adapter.KIND, {k: arrays[k] for k in names if k in arrays},
                      prompt_id=job_id, keep=KEEP)
    if key and adapter.ROW in arrays and adapter.SCOPE in arrays:
        from client import taste
        taste.capture(key, adapter.KIND, {k: arrays[k] for k in (adapter.ROW, adapter.SCOPE)},
                      prompt_id=job_id, keep=KEEP)


def finished(handle, rows):
    """A clip whose prompt was left out: nothing about the typed words belongs to it, and its conditioning is the ideas'."""
    from . import adapter
    rows.pop(adapter.ROW, None)
    rows.pop(adapter.SCOPE, None)
    if "prompt_dropped_v1" not in rows:
        return rows
    import numpy as np
    out = {name: value for name, value in rows.items() if name not in ("words_v2", "contexts_v2", "told_cond_v1")}
    if "told_cond_v1" in rows:
        out["cond"] = rows["told_cond_v1"]
    if "terms_v1" in out:
        out["terms_v1"] = out["terms_v1"].astype(np.uint64)
    return out


def predict_unrated(capture, history):
    """Score paths locally before voting. Only the executed row earns labels."""
    import numpy as np

    def paths(data):
        x = data.get("paths_v1")
        if x is not None and x.shape == (len(TRIALS) + 1, 12) and np.isfinite(x).all():
            return x.astype(np.float64)
        return None

    current = paths(capture)
    if current is None:
        return {}
    examples = [(x[0], feedback(row)) for row in history
                if set(row.get("faults") or {}) != {"adherence"} and row["reward"] and (x := paths(row["rows"])) is not None]
    if len(examples) < 12:
        return {}
    x, y = map(np.asarray, zip(*examples))
    # Regularized least squares per aspect. A constant label cannot
    # distinguish paths. Save its historical mean as the null forecast.
    center, scale = x.mean(0), x.std(0).clip(min=1e-6)
    train = ((x - center) / scale).clip(-3, 3)
    baseline = y.mean(0)
    coef = np.linalg.solve(train.T @ train + 12 * np.eye(train.shape[1]), train.T @ (y - baseline))
    predictions = (baseline + ((current - center) / scale).clip(-3, 3) @ coef).clip(0, 1)
    return {"forecast_v1": predictions.astype(np.float32), "baseline_v1": baseline.astype(np.float32)}
