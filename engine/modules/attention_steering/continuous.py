"""Kernel-smoothed Beta posteriors for the two bounded H3 controls."""
import numpy as np

from . import TRIALS


def choose(history, context, transfer, interval, prior, near):
    pairs = np.asarray([p for p, _, _ in history])
    votes = np.array([v for _, v, _ in history], dtype=float)
    # A corroborating trajectory is at most a quarter of a motion vote.
    extra = np.asarray(transfer)
    votes[:, 0] = (votes[:, 0] + extra.clip(min=0)) / (1 + abs(extra))
    age = np.arange(len(history)-1, -1, -1)
    weight = np.asarray(context) * (.05 + .95 * np.exp2(-age / 9))
    last = pairs[-1]
    # Broad coverage first, then refine the optimum locally. No sampling RNG.
    axis = np.linspace(-.06, .06, 13)
    initial = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    probes = np.asarray(TRIALS)
    bias = np.array([prior.get(t, np.zeros(4)) for t in TRIALS])
    # Preserve a sharp preference when nearby settings were explicitly rejected.
    # Keep occasional exploration even when the same two recipes keep winning.
    window = {1: 3, 3: 6, 6: 10}[interval]
    clustered = np.linalg.norm(pairs[-window:] - last, axis=1).max() < .016
    # Cover new ground during a run of outright dislikes. The last accepted
    # region may be obsolete, so count distances only since that verdict.
    rejected = []
    for pair, verdict, _ in reversed(history):
        if any(verdict):
            break
        rejected.append(pair)
    search = len(rejected) >= 3 or clustered
    if not search and interval != 1:
        negatives = [t for (t, v, _), w in zip(history[-12:], context[-12:]) if w >= .5 and not any(v)]
        for j in range(len(history)-1, max(-1, len(history)-7), -1):
            trial, verdict, _ = history[j]
            if not all(verdict) or context[j] < .5:
                continue
            base = near.get(trial, trial)
            options = [base] + [t for t, parent in near.items() if parent == base]
            if any(np.linalg.norm(np.subtract(t, trial)) < .016 for t in negatives):
                for option in options:
                    if option != history[-1][0] and option not in negatives:
                        return option
    curiosity = 3.0 if clustered else 1.3 if search else {1: 1., 3: .42, 6: .12}[interval]

    faults = [f.get("motion") for _, _, f in history]
    motion_faults = np.array([bool(f) for f in faults])
    axes = np.array([(1., .25) if f == "wrong" else (.25, 1.) for f in faults if f])

    def best(points):
        points = points.clip(-.06, .06).round(4)
        distance = np.linalg.norm(points-last, axis=1)
        # Avoid an identical rerun and targets too small to measure reliably.
        valid = (distance >= .002) & (abs(points).max(1) >= .004)
        points, distance = points[valid], distance[valid]
        if not len(points):
            return None
        diff = (points[:, None] - pairs) / .018
        squared = np.square(diff)
        kernel = np.exp(-.5 * squared.sum(2)) * weight
        counts = kernel.sum(1, keepdims=True)
        mean = (1 + kernel @ votes) / (2 + counts)
        # Carry targeted motion complaints further along the unblamed axis.
        if motion_faults.any():
            residual = np.exp(-.5 * (squared[:, motion_faults, :] * axes).sum(2))
            additional = (residual * weight[motion_faults] - kernel[:, motion_faults]).sum(1)
            mean[:, 0] *= (2 + counts[:, 0]) / (2 + counts[:, 0] + additional)
        if prior:
            proximity = np.exp(-.5 * np.square((points[:, None]-probes)/.018).sum(2))
            mean += proximity @ bias / proximity.sum(1, keepdims=True).clip(min=1)
        # Combination of weakest and average aspect, with an uncertainty bonus.
        utility = .5 * (mean.min(1) + mean.mean(1)) + curiosity / np.sqrt(3 + counts[:, 0])
        if len(rejected) >= 3:
            utility += .14 * np.sqrt(squared[:, -len(rejected):].sum(2).min(1))
        if interval != 3 and votes[-1, :3].min() > .5:
            utility += (.22 if interval == 1 else -.38) * distance / .17
        return points[utility.argmax()]

    point = best(np.concatenate((initial, pairs[-12:])))
    offsets = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)), -1).reshape(-1, 2)
    for step in (.003, .0008, .0002, .0001):
        refined = best(point + offsets*step)
        if refined is not None:
            point = refined
    return tuple(map(float, point))
