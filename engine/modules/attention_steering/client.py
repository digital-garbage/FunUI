"""Deterministic, bounded exploration of joint focus settings, local to a checkpoint."""
import hashlib

from client.taste import FOCUS_ROWS
from . import ID, MAX_RANGE, START, TRIALS, explorer, continuous, idea_votes, own_ideas, phrases, preferences, policy, PHASES

KEEP = FOCUS_ROWS

KIND = ID
REQUIRED_CAPTURE = "focus"


def automatic_key(manifest):
    file = ((manifest.get("model") or {}).get("files") or {}).get("denoiser") or {}
    identity = file.get("sha256") or file.get("name") or "unknown"
    return key_for(identity)


def key_for(identity):
    return "H3-focus-" + hashlib.sha256(identity.encode()).hexdigest()[:20]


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


HISTORY_LIMIT = 2048


def shortlist(history, prompt, clips):
    """Keep recent pieces, then rotate older ones without discarding the local library."""
    if len(history) <= HISTORY_LIMIT:
        return history
    recent = HISTORY_LIMIT // 2
    older = history[:-recent]
    start = (int(own_ideas.digest(prompt), 16) + clips * recent) % len(older)
    return [older[(start + i) % len(older)] for i in range(HISTORY_LIMIT - recent)] + history[-recent:]


def candidates(history, said, prompt, clips, seed, full=False, groups=None):
    """One pass over shortcuts before seconds. Rotate overflowing groups across seeds."""
    from collections import deque
    if groups is None:
        groups, _ = own_ideas.shortcut_groups()
    if full:
        seen = {p for _, p in said}
        result = []
        for group in [history, *groups]:
            for kind, phrase in group:
                if phrase not in seen and len(phrase) <= own_ideas.MAX_CHARS:
                    seen.add(phrase)
                    result.append([kind, phrase])
        return result
    if not groups:
        return shortlist(history, prompt, clips)
    offset = int(own_ideas.digest(f"{prompt}/{seed}"), 16) + clips
    start = offset % len(groups)
    queue = deque()
    for group in groups[start:] + groups[:start]:
        pos = offset % len(group)
        queue.append(deque(group[pos:] + group[:pos]))
    seen = {p for _, p in said}
    selected = []
    def take(group, limit):
        while group and len(selected) < limit:
            kind, p = group.popleft()
            if p not in seen:
                seen.add(p)
                selected.append([kind, p])
                return

    # Leave room for rated history even with hundreds of shortcuts.
    limit = HISTORY_LIMIT - min(len(history), HISTORY_LIMIT // 8)
    for _ in range(len(queue)):
        group = queue.popleft()
        take(group, limit)
        if group:
            queue.append(group)
    past = deque(reversed(shortlist(history, prompt, clips)))
    while past and len(selected) < HISTORY_LIMIT:
        take(past, HISTORY_LIMIT)
    while queue and len(selected) < HISTORY_LIMIT:
        group = queue.popleft()
        take(group, HISTORY_LIMIT)
        if group:
            queue.append(group)
    # The reader starts from the end when it has to spread the work over runs.
    return selected[::-1]


def prepare(run):
    settings = getattr(run, "settings", None) or {}
    if settings.get("force") and not settings.get("ideas_only"):
        run.note("forced strength: your ratings are not used, and nothing is learned from this clip")
        return {}, {}
    rows = run.taste.rows(KIND)
    from client.rating_context import matching
    local = matching(rows, run.prompt, run.cond)
    from .adherence import corrections, grip
    correction = corrections(local)
    counts = len(rows), len(local)
    least = max(grip(local), .5 * grip(rows[-20:]))                 # clips of this prompt first, then how H3 has been doing lately
    ideas = idea_votes.collect(rows, local)
    # A prompt about to be rewritten gives no ideas: the text that replaces it does, and comes back with the clip.
    rewritten = getattr(run, "rewritten", False)
    others, said = own_ideas.learn(run.taste, "" if rewritten else run.prompt)
    offered, replacements = [], []
    full = bool(settings.get("full_dictionary"))
    if rewritten or not own_ideas.about_children(run.prompt):
        groups, replacements = own_ideas.shortcut_groups()
        offered = candidates(others, said, run.prompt, ideas.get("clips", 0), getattr(run, "seed", None), full, groups)
        if full:
            ideas["full_dictionary"] = True
    offered.extend(list(x) for x in said)
    if offered or rewritten:
        ideas["own"] = offered
        actions = {phrases.key(p) for k, p in offered if k == "action"}
        sentences = {phrases.key(p) for k, p in offered if k == "action" and p.endswith(".")}
        ideas["order"] = idea_votes.orders(rows, local, actions, own_ideas.order(run.taste), sentences)
        ideas["mixes"], ideas["around"] = idea_votes.mixes(rows, local), idea_votes.around(rows, offered)
        ideas["together"] = idea_votes.together(rows, own_ideas.scenes(run.taste),
                                                [] if own_ideas.about_children(run.prompt) else replacements, offered, full)
        ideas["wanted"] = idea_votes.wanted(local)
        ideas["typed"] = "" if rewritten else own_ideas.digest(run.prompt)
    lacking = own_ideas.missing(local, correction.get("words", []), run.prompt, own_ideas.cut(run.prompt))
    if lacking:
        ideas["missing"] = lacking

    if settings.get("ideas_only"):
        run.note(f"{counts[0]} model ratings, {counts[1]} matching, only ideas are added")
        return {"ideas": ideas} if ideas else {}, {"said_v1": own_ideas.numbers(said)}

    def other_feedback(row):
        return set(row.get("faults") or {}) != {"adherence"}

    local = [r for r in local if other_feedback(r)]
    rows = [r for r in rows if other_feedback(r)]
    prompt, temporal = choose(local or rows, run.cond, matched=bool(local))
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
    plan = {"prompt": prompt, "temporal": temporal}
    diagnostics = {}
    directions = preferences.semantics(local, run.prompt, diagnostics)
    for key in correction.get("words", []):
        directions.pop(str(key), None)
    if local:
        plan["semantic_stats"] = diagnostics
    if correction:
        plan["correction"] = correction
    for name, value in (("gains", gains), ("phases", phases if phases != PHASES[0] else None),
                        ("recipes", approved), ("directions", directions), ("ideas", ideas)):
        if value:
            plan[name] = value
    return plan, {"said_v1": own_ideas.numbers(said)}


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


def finished(store, rows):
    """What a finished clip brought back, before it is kept for its rating. A prompt rewritten on the backend, and each later one of a
    streamed clip, arrive as text: their pieces are kept with
    those of the typed ones, and the text itself is not stored."""
    rows = dict(rows)
    text = rows.pop("prompt_text", None)
    actual = bytes(text.tolist()).decode("utf-8", "ignore") if text is not None else ""
    if rows.pop("timed_opening", None) is not None:
        from client.rating_context import signature
        rows.pop("said_v1", None)
        rows["terms_v1"] = signature(actual)
    if actual:
        _, said = own_ideas.learn(store, actual)
        typed = rows.get("said_v1")
        if said:
            rows["said_v1"] = own_ideas.numbers(said, () if typed is None else [int(k) for k in typed.ravel() if k])
    return rows
