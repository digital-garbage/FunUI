"""Online motion policy for H3 and LTX. Keep old movement examples separate from actual adapter trials."""
import numpy as np

from . import adapter, motion_taste

KIND = "h3_motion"
ROW = "motion_trial_v1"
SCOPE = "motion_scope_v1"
TRACK = "motion_v1"
# Translation (y, x), expansion, rotation, local contrast, two rhythm phases, foreground motion.
WIDTH = 8
BLOCKS = 16
DEPTH = "motion_depth_v1"
JOIN = 5                              # latent frames (17 video frames) over which the change grows after a join


def depths(trials, seed, amount):
    """Learn from per-block exploration actually applied, never older input-only trials."""
    center = np.full(BLOCKS, .20)
    for row in trials:
        sample = row["rows"].get(DEPTH)
        if not (isinstance(sample, np.ndarray) and sample.shape == (3, BLOCKS)
                and sample.dtype.kind == "f" and np.isfinite(sample).all() and np.abs(sample).max() <= 1):
            continue
        _, probe, mask = sample
        faults = row.get("faults") or {}
        motion = faults.get("motion")
        if motion in ("little", "missing", "excessive"):
            update = .025 if motion != "excessive" else -.035
        elif not motion and faults.get("variability"):
            continue
        else:
            reward = {"great": .65, "exceptional": 1.}.get(row.get("grade"), .25) if row["reward"] > 0 else -1.
            update = reward * .4 * probe
        center = np.clip(center + (mask == 1) * (update + .02 * (.20-center)), .065, .32)
    rng = np.random.default_rng([int(seed or 0) % (1 << 64), 516])
    draw = np.clip(center + amount * rng.uniform(-.12, .12, BLOCKS), .04, .36)
    return [draw.tolist(), (draw-center).tolist()]


def describe(rows):
    """Convert reliable tracks into compact targets without forwarding any previous clip."""
    found = []
    for row in reversed(rows):
        track = row["rows"].get(TRACK)
        if (isinstance(track, np.ndarray) and track.shape == (3, 6, 4, 110) and track.dtype.kind == "f"
                and np.isfinite(track).all() and np.abs(track).max() <= 2.01
                and track[..., 74:].min() >= 0 and track[..., 74:].max() <= 1):
            found.append((row, track))
            if len(found) == 256:
                break
    if not found:
        return []
    movement, ok = motion_taste.describe(np.stack([track for _, track in found]))
    results = []
    for (row, _), windows, good in zip(found, movement, ok):
        if not good or not np.isfinite(windows).all():
            continue
        camera = windows[:, :4]
        local = windows[:, 6]
        speed = np.linalg.norm(camera, axis=1) + local
        rhythm = [speed[0] - speed[2], speed[1] - speed[3]]
        results.append((row, np.tanh(3 * np.r_[camera.mean(0), local.mean(), rhythm, (local * windows[:, 7]).mean()])))
    return results


def prepare(run, history):
    identity = adapter.scope(run.model_files, "motion")
    target = np.frombuffer(bytes.fromhex(identity), dtype=np.uint8)
    trials = []
    for row in run.taste.rows(KIND):
        data = row["rows"]
        x = data.get(ROW)
        faults = row.get("faults") or {}
        if (np.array_equal(data.get(SCOPE), target) and isinstance(x, np.ndarray)
                and x.shape == (2, WIDTH) and x.dtype.kind == "f" and np.isfinite(x).all()
                and np.abs(x).max() <= 1.001 and row["reward"]
                and (not faults or "motion" in faults or "variability" in faults)
                and not row.get("axis")):
            trials.append(row)
    # Legacy tracks teach preferred movement, never which weights caused it.
    examples = describe([r for r in history if r["reward"] > 0 and ROW not in r["rows"]])
    measured = describe(trials)
    by_id = {id(row): m for row, m in measured}
    rng = np.random.default_rng([int(run.seed or 0) % (1 << 64), 5197])
    amount = float(run.settings.get("interpret_exploration", .6)) if (
        getattr(run, "family", "") != "ltx" and run.settings.get("interpret") and run.settings.get("manual_exploration")) else .6
    weights = np.zeros(WIDTH)
    spread = 1.
    for row in trials:
        faults = row.get("faults") or {}
        motion, variety = faults.get("motion"), faults.get("variability")
        spread = 1 + .85 * (spread - 1)
        if variety:
            spread += .45 if variety == "repetitive" else -.35
        if variety and not motion:
            continue
        draw, perturbation = row["rows"][ROW]
        if motion in ("little", "missing", "excessive"):
            sign = -1 if motion == "excessive" else 1
            # Explicit amount feedback also works before a response model exists.
            weights[[4, 7]] += .24 * sign
            weights[:4] *= 1.12 if sign > 0 else .65
            if sign < 0:
                weights[5:] *= .7
        else:
            reward = {"great": .65, "exceptional": 1.}.get(row.get("grade"), .25) if row["reward"] > 0 else -1.
            weights = .98 * weights + .35 * reward * perturbation
            if motion == "wrong":
                spread += .45
                weights -= .14 * draw
        if row["reward"] > 0 and id(row) in by_id:
            examples.append((row, by_id[id(row)]))
        weights = np.clip(weights, -.85, .85)
    center = weights.copy()
    center[7] += .35  # Try extending coherent motion from the first clip.
    if examples:
        # Choose a single liked pattern so opposite pans don't always cancel.
        scores = np.array([{"great": 2., "exceptional": 4.}.get(r.get("grade"), 1.) for r, _ in examples])
        pick = rng.choice(len(examples), p=scores / scores.sum()) if amount else scores.argmax()
        goal = examples[pick][1]
        if len(measured) >= 4:
            # Learn how signed trials moved the probes, allowing cross-effects between controls.
            x = np.stack([r["rows"][ROW][0] for r, _ in measured]).astype(float)
            y = np.stack([v for _, v in measured])
            design = x - x.mean(0)
            response = np.linalg.solve(design.T @ design + np.eye(WIDTH), design.T @ (y-y.mean(0)))
            error = goal - (y.mean(0) + (center-x.mean(0)) @ response)
            center += .45 * np.tanh(response @ error)
        else:
            center += .22 * goal
    center = np.clip(center, -.85, .85)
    draw = np.clip(center + min(1., amount * np.clip(spread, .4, 1.8)) * rng.uniform(-1, 1, WIDTH), -1., 1.)
    return dict(scope=identity, count=len(trials), examples=len(examples), measured=len(measured),
                depth=depths(trials, run.seed, amount), trial=[draw.tolist(), (draw-center).tolist()])


def coarse_flow(previous, now, reach=2):
    """(how each place moved beyond the pan, in cells, and a mask) where one cell is a large piece of the picture and much time passes
    between two frames (LTX: 32 pixels, 8 frames). A subject seldom moves by whole cells there, so the offset is read between them,
    at the places that no longer look like the frame before as the rest of the picture does."""
    import torch
    import torch.nn.functional as F

    n, _, h, w = now.shape
    reach = reach if min(h, w) >= 6 else 1
    side = 2 * reach + 1
    shared = (previous + now).mean((0, 2, 3), keepdim=True) / 2              # what every place has makes them all look alike
    before, current = F.normalize(previous - shared, dim=1), F.normalize(now - shared, dim=1)
    padded = F.pad(before, (reach,) * 4)
    scores = torch.stack([(current * padded[:, :, y:y+h, x:x+w]).sum(1) for y in range(side) for x in range(side)], dim=1)
    inner = (slice(None), slice(None), slice(reach, -reach), slice(reach, -reach))
    pan = scores[inner].mean((2, 3)).argmax(1).view(n, 1, 1, 1)
    still = scores.gather(1, pan.expand(n, 1, h, w))
    usual = still[inner].flatten(1).median(1).values.view(n, 1, 1, 1)
    share = (scores * 12).softmax(1)
    at = torch.arange(side * side, device=now.device).view(1, -1, 1, 1)
    offsets = torch.cat(((share * (at % side)).sum(1, keepdim=True) - pan % side, (share * (at // side)).sum(1, keepdim=True) - pan // side), dim=1)
    valid = ((scores.amax(1, keepdim=True) - .35) * 3).clamp(0, 1) * ((usual - still - .1) * 3).clamp(0, 1)
    valid = F.pad(valid[:, :, 1:-1, 1:-1], (1, 1, 1, 1))
    flow = F.avg_pool2d(offsets * valid, 3, 1, 1)
    return flow, ((flow.norm(dim=1, keepdim=True) - .2) * 3).clamp(0, 1)     # neighbours that disagree about the way cancel out


def fine_flow(previous, now):
    """The same where a subject crosses a cell or so between two frames (H3)."""
    import torch
    import torch.nn.functional as F

    n, _, h, w = now.shape
    before = F.normalize(previous, dim=1)
    current = F.normalize(now, dim=1)
    padded = F.pad(before, (1, 1, 1, 1))
    scores = []
    for y in range(3):
        for x in range(3):
            scores.append((current * padded[:, :, y:y+h, x:x+w]).sum(1))
    scores = torch.stack(scores, dim=1)
    # Exclude the border from both the pan vote and the foreground correction.
    pan = scores[:, :, 1:-1, 1:-1].mean((2, 3)).argmax(1).view(n, 1, 1, 1)
    best, where = scores.max(1, keepdim=True)
    gap = best - scores.gather(1, pan.expand_as(best))
    valid = ((best - .35) * 3).clamp(0, 1) * ((gap - .1) * 3).clamp(0, 1)
    valid = F.pad(valid[:, :, 1:-1, 1:-1], (1, 1, 1, 1))
    offsets = torch.cat((where % 3 - pan % 3, where // 3 - pan // 3), dim=1).float()
    flow = F.avg_pool2d(offsets * valid, 3, 1, 1)
    # Isolated coincidences in noise should not count as subject movement.
    support = F.avg_pool2d(valid, 3, 1, 1)
    mask = ((support - .32) * 3).clamp(0, 1) * (flow.norm(dim=1, keepdim=True) * 2).clamp(0, 1)
    return flow, mask


def foreground(previous, now, grid, source=None, large_cells=False):
    """Estimate local displacement beyond the dominant pan, without wrapping edges.

    A localized coherent flow is evidence of an independently moving subject.
    This cannot identify people or distinguish them from other moving objects.
    """
    import torch.nn.functional as F

    h, w = now.shape[2:]
    flow, mask = (coarse_flow if large_cells else fine_flow)(previous, now)
    delta = flow.movedim(1, -1) * grid.new_tensor([2/(w-1), 2/(h-1)])
    source = now if source is None else source
    shifted = F.grid_sample(source, grid + delta, padding_mode="border", align_corners=True)
    return mask * (shifted - source)


def adjust(video, prefix, controls, evidence=None, forecast=None, large_cells=False, chunk=0, chunks=1):
    """Change only new video latents. Never feed the end of a shot back to its start.

    A streamed clip is `chunks` equal pieces and this is piece `chunk`: its rhythm is its stretch of the whole clip's, and where it
    continues earlier footage the change grows from nothing, so the movement does not jump at the join."""
    import torch
    import torch.nn.functional as F

    source = video[0, :, prefix:].transpose(0, 1).float()
    frames, _, h, w = source.shape
    if frames < 2 or min(h, w) < 2:
        return video
    previous, now = source[:-1], source[1:]
    dy, dx, zoom, roll, local, beat, swing, subject = controls
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=video.device, dtype=torch.float32),
                          torch.linspace(-1, 1, w, device=video.device, dtype=torch.float32), indexing="ij")
    grid = torch.stack((x - 2*(dx + zoom*x - roll*y)/(w-1), y - 2*(dy + zoom*y + roll*x)/(h-1)), dim=-1)
    warped = F.grid_sample(previous, grid.expand(frames-1, -1, -1, -1), padding_mode="border", align_corners=True)
    residual = now - previous
    # Estimate locally changing areas relative to this frame, without a subject mask.
    energy = residual.square().mean(1, keepdim=True)
    gate = (energy / energy.mean((2, 3), keepdim=True).clamp_min(1e-6) - .8).clamp(0, 1)
    at = torch.arange(frames-1, device=video.device, dtype=torch.float32) + chunk*frames + .5
    t = at * (2*np.pi / max(4, chunks*frames-1))
    pulse = (beat*t.sin() + swing*t.cos())[:, None, None, None]
    change = .09 * (warped - previous) + (.13 * local * gate + .06 * pulse) * residual
    if subject and min(h, w) >= 4:
        guide = source
        if forecast is not None and forecast.shape == video.shape and forecast.device == video.device:
            guide = forecast[0, :, prefix:].transpose(0, 1).float()
        movement = foreground(guide[:-1], guide[1:], torch.stack((x, y), dim=-1), now, large_cells)
        if evidence is not None:
            evidence.append((movement.abs() > 1e-5).any())
        change = change + .18 * subject * movement
    # Limit each frame's RMS change and preserve its original scale.
    rms = now.square().mean((1, 2, 3), keepdim=True).sqrt()
    size = change.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
    change = change * (.16 * rms / size).clamp_max(1.)
    if chunk or prefix:
        joined = torch.arange(1, frames, device=video.device, dtype=torch.float32) / JOIN
        change = change * joined.clamp_max(1.)[:, None, None, None]
    out = now + change
    out = out * (rms / out.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6))
    result = video.clone()
    result[0, :, prefix+1:] = torch.where(torch.isfinite(out), out, now).transpose(0, 1).to(video)
    return result


class Motion:
    large_cells = False
    strength = "adapter_scale"           # the run's value that says how much this prompt leaves it

    def __init__(self, run, plan):
        import torch
        self.run = run
        identity = adapter.scope(run.values["sampling_manifest"]["model"]["files"], "motion")
        self.trial = torch.tensor(plan["trial"], device="cpu", dtype=torch.float32)
        if (plan.get("scope") != identity or self.trial.shape != (2, WIDTH)
                or not torch.isfinite(self.trial).all() or self.trial.abs().max() > 1.001):
            raise ValueError("Invalid motion adapter plan")
        self.scope = torch.tensor(list(bytes.fromhex(identity)), dtype=torch.uint8, device="cpu")
        self.depth = torch.tensor(plan.get("depth", [[0.] * BLOCKS] * 2), device="cpu", dtype=torch.float32)
        if (self.depth.shape != (2, BLOCKS) or not torch.isfinite(self.depth).all()
                or self.depth[0].min() < 0 or self.depth.abs().max() > .361):
            raise ValueError("Invalid motion block strengths")
        self.gains = self.depth[0].tolist()
        self.hits = {}
        self.patches = None
        self.kept = None
        self.paired = False
        self.controls = self.trial[0].tolist()
        self.plan = plan
        self.changed = {}
        self.applied = False
        self.evidence = []
        self.forecast = None
        self.committed = []
        self.scale = 1.

    def prediction(self, video):
        state = self.run.hooks.state
        if state.suggesting:
            return
        self.patches = None
        if state.negative:                               # the clip's own answer comes next
            return
        if not state.reading and not state.probing and self.controls[7]:
            # Keep only the video, never a view that holds the full sampler buffer.
            self.forecast = video.detach().clone()

    def __call__(self, video, prefix):
        state = self.run.hooks.state
        if state.suggesting or self.paired:              # a second answer to the same step starts from the same changed clip
            self.paired = False
            result, self.patches = self.kept or (video, None)
            return result
        self.paired = state.negative                     # guidance asks for the negative prompt's answer first, then for the prompt's
        self.patches = self.kept = None
        if state.reading or state.probing or not any(self.controls):
            return video
        chunk = self.run.values.get("stream_chunk", (0,))[0]
        chunks = self.run.values.get("stream_chunks", 1) if "stream_chunk" in self.run.values else 1
        evidence = self.evidence if state.step not in self.changed else None
        self.scale = self.run.values.get(self.strength, 1.)
        controls = [c * self.scale for c in self.controls]
        result = adjust(video, prefix, controls, evidence, self.forecast, self.large_cells, chunk, chunks)
        self.forecast = None
        if result is not video and any(self.gains):
            self.patches = self.patched(result.float() - video.float())
            self.skip = (prefix + 1) * (self.patches.shape[0] // video.shape[2])
        if result is not video and state.step not in self.changed:
            self.changed[state.step] = (result != video).any()
        self.kept = (result, self.patches)
        return result

    def patched(self, delta):
        """A change of the clip as the model's rows take it in: [rows, patch]."""
        from engine.models.h3.dit import pad_to_patch_size, patchify_video
        patch = self.run.model.denoiser.patch_size
        return patchify_video(pad_to_patch_size(delta, patch), patch)

    def projection(self):
        return self.run.model.denoiser.video_patch_proj

    def block(self, i, hidden, layout, offset=0):
        if i >= BLOCKS or self.patches is None or not self.gains[i]:
            return
        span = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
        if not span or span[1] - span[0] != len(self.patches):
            return
        self.write(i, hidden, span, offset)

    def write(self, i, hidden, span, offset=0):
        """Use one rotating quarter of the video projection per block. `hidden` [rows, width] is changed in place.

        Each channel gets four bounded additions across 16 blocks. Keep only the
        small patch differences between calls, never a full hidden-state copy.
        """
        import torch
        start, end = max(span[0]+self.skip, offset), min(span[1], offset+len(hidden))
        if start >= end:
            return
        width = hidden.shape[-1]
        lo, hi = width * (i % 4) // 4, width * (i % 4 + 1) // 4
        proj = self.projection()
        # A quantized file may store this layer in codes or with a separate scale. Only the layer itself can read those.
        plain = proj.weight.dtype in (torch.float32, torch.bfloat16, torch.float16) and proj.weight.shape[0] == width
        weight = proj.weight[lo:hi].to(hidden.device, torch.float32) if plain else None
        changed = []
        for a in range(start, end, 8192):
            b = min(end, a+8192)
            part = hidden[a-offset:b-offset, lo:hi]
            patches = self.patches[a-span[0]:b-span[0]]
            if plain:
                delta = torch.nn.functional.linear(patches.to(hidden.device), weight)
            else:
                patches = patches.to(proj.weight.device)
                delta = (proj(patches).float() - proj(torch.zeros_like(patches[:1])).float())[:, lo:hi].to(hidden.device)
            edited = torch.add(part.float(), delta, alpha=self.gains[i]).to(part)
            edited = torch.where(torch.isfinite(edited), edited, part)
            changed.append((part != edited).any())
            part.copy_(edited)
        key = (self.run.hooks.state.step, i, hidden.device)
        hit = torch.stack(changed).any()
        self.hits[key] = hit | self.hits[key] if key in self.hits else hit

    def report(self):
        import torch
        steps = int(torch.stack(list(self.changed.values())).sum()) if self.changed else 0
        self.forecast = None
        self.changed.clear()
        subject = int(torch.stack(self.evidence).sum()) if self.evidence else 0
        self.evidence.clear()
        coverage = np.zeros((self.run.hooks.state.steps, BLOCKS), dtype=bool)
        for device in {k[2] for k in self.hits}:
            keys = [key for key in self.hits if key[2] == device]
            for (step, i, _), hit in zip(keys, torch.stack([self.hits[k] for k in keys]).tolist()):
                if 0 <= step < len(coverage):
                    coverage[step, i] |= hit
        self.hits.clear()
        self.last = (steps, subject, coverage.any(0))
        self.applied = steps > 0
        return (f"motion adapter {steps}/{self.run.hooks.state.steps} steps changed, "
                f"motion blocks 0-15: {coverage.any(0).sum()}/{BLOCKS} changed ({coverage.sum()}/{coverage.size} block steps), "
                f"motion strength {self.scale:.0%}, foreground motion detected in {subject} steps, rated trials {int(self.plan['count'])}, {int(self.plan['examples'])} liked motion examples, "
                f"{int(self.plan['measured'])} measured trials")

    def commit(self):
        if self.applied:
            self.committed.append(self.last)
        self.applied = False
        self.forecast = None

    def save(self):
        if self.applied and not self.committed:
            self.committed.append(self.last)
        if self.committed:
            import torch
            steps, subject, masks = zip(*self.committed)
            steps, subject = sum(steps), sum(subject)
            mask = torch.from_numpy(np.any(masks, axis=0)).float()
            if mask.any():
                self.run.capture(DEPTH, torch.cat((self.depth, mask[None])))
            if len(self.committed) > 1:
                self.run.note(f"Steering applied, motion adapter changed {steps} steps across "
                              f"{len(self.committed)} chunks, foreground motion detected in {subject} steps")
            if not subject:
                self.trial[:, 7] = 0.
            self.run.capture(ROW, self.trial)
            self.run.capture(SCOPE, self.scope)


class LTXMotion(Motion):
    """The same on LTX, whose picture rows are a stream of their own, one row for each place of the clip."""

    large_cells = True
    strength = "motion_scale"

    def patched(self, delta):
        return delta[0].flatten(1).T

    def projection(self):
        return self.run.model.denoiser.patchify_proj

    def around(self, i, rows, inner):
        """One block of the model with its share of the change added to the picture's rows on the way in."""
        if i < BLOCKS and self.patches is not None and self.gains[i]:
            video = rows[0].clone()                      # another module may still hold the rows as they were
            self.write(i, video[0], (0, len(self.patches)))
            rows = (video, *rows[1:])
        return inner(rows)
