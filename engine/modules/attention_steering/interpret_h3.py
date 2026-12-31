"""One positive reading, multiple depths, one change after H3's token refiner."""
from contextlib import ExitStack, contextmanager

import math

import torch
from torch.nn.functional import normalize

from . import concepts
from .interpretation import ROW, WIDE, READINGS


@contextmanager
def collect(model, text, wide=False):
    """Take the tail of the last reading only. Pictures, template and first reading stay out."""
    depths = {}
    with ExitStack() as stack:
        if text:
            layers = model.text_encoder.model.layers
            n = len(model.tokenizer.encode_text(text))

            def take(index):
                def save(module, args):
                    depths[index] = args[0][0, -n:].detach().clone()
                return save

            if n:
                fractions = (.2, .6, .9) + ((.4, .75, .96) if wide else ())
                for index, fraction in enumerate(fractions):
                    layer = layers[int(len(layers) * fraction)]
                    stack.callback(layer.register_forward_pre_hook(take(index)).remove)
        yield depths


def change(words, basis, direction, strength):
    """Rotate each row toward its sampled direction, preserving its original length."""
    old = words.float()
    size = old.norm(dim=-1, keepdim=True)
    axis = (basis * direction.reshape(len(basis), -1, 1)).sum(0)
    along = normalize(old, dim=-1)
    tangent = axis - (axis * along).sum(-1, keepdim=True) * along
    new = size * normalize(along + strength * normalize(tangent, dim=-1), dim=-1)
    return torch.where(torch.isfinite(new).all(-1, keepdim=True), new, old).to(words)


def independent(basis):
    """Keep the original axes intact. Remove their span from the extra directions per token."""
    frame = []
    for vector in basis:
        for axis in frame:
            vector = vector - (vector * axis).sum(-1, keepdim=True) * axis
        size = vector.norm(dim=-1, keepdim=True)
        frame.append(torch.where(size > 1e-4, vector / size.clamp_min(1e-4), 0.))
    return torch.cat((basis[:3], torch.stack(frame[3:])))


def evolve(axis, index, exploration):
    """Smooth bounded turns around the initial choice. Never accumulate a random walk."""
    if not index or not exploration:
        return axis
    side = torch.roll(axis, 1) - torch.roll(axis, -1)
    if side.norm() < 1e-5:
        side = axis.new_tensor([1., -1., 0.])
    side = normalize(side, dim=0)
    turn = math.sin(index * .83) * side + (1 - math.cos(index * .83)) * torch.linalg.cross(axis, side)
    return normalize(axis + .55 * exploration * turn, dim=0)


def specialize(draw, count, groups, plan):
    """Apply a bounded offset to the shared three axes. Keep extra depths and strength intact."""
    directions = draw.flatten()[:, None].expand(-1, count).clone()
    shifts = {}
    for key, indices in groups.items():
        offset, trained = plan[str(key)]
        delta = draw.new_tensor(offset)
        if delta.shape != (3,) or not delta.norm() <= .851:
            raise ValueError("Invalid word interpretation")
        axis = normalize(draw[0] + delta, dim=0)
        directions[:3, indices] = axis[:, None]
        shifts[key] = (axis - draw[0], indices, trained)
    return directions, shifts


def attach(run, plan):
    values = run.values
    depths = values.pop("encoder_depths", None)
    if plan is None or not depths:
        run.note("Learned interpretation skipped: no prompt depths or no interpretation plan")
        return None
    if (not isinstance(plan, list) or len(plan) != 5 or not all(isinstance(v, (float, int)) for v in plan)
            or not 0 <= plan[0] <= 2 or not 0 <= plan[1] <= 1 or not .999 <= sum(v*v for v in plan[2:]) <= 1.001):
        raise ValueError("Invalid interpretation plan")
    strength, exploration = plan[:2]
    stop = values["prompt"].shape[1]
    start = max(1, stop - depths[0].shape[0])
    if strength == 0 or start >= stop:
        run.note("Learned interpretation skipped: zero strength or no words after the first row")
        return None
    net, state = run.model.denoiser, run.hooks.state
    mode = READINGS.index(getattr(run.model, "reading", "once"))
    wide = run.learned.get("wide_direction") if run.settings.get("wide_interpret") else None
    if wide is not None and (not isinstance(wide, list) or len(wide) != 3
                             or not all(isinstance(v, (float, int)) for v in wide)
                             or not .999 <= sum(v*v for v in wide) <= 1.001):
        raise ValueError("Invalid wide interpretation direction")
    axes = torch.tensor(plan[2:] + (wide or []), device="cpu", dtype=torch.float32).view(-1, 3)
    reader = None
    if run.settings.get("reader_adapter") and run.learned.get("reader_adapter"):
        from .adapter import Reader
        reader = Reader(run, run.learned["reader_adapter"])
        values["adapter_start"] = start
    vary = run.settings.get("evolve_chunks")
    word_plan = run.learned.get("concepts", {}) if run.settings.get("concepts") else {}
    main_read = [values["prompt"], depths, None, {}]
    if word_plan:
        main_read[3] = concepts.locate(word_plan, values["spoken"], values["prompt_offsets"](),
                                       values["text_tags"], start, stop)
    applied, accumulated = {}, {}
    different = None
    basis = initial = changed = current = None
    observations, draws = {}, {}
    pending, totals = {}, {}
    chunks = seen = 0

    def encode_read(encode, text, skip):
        with collect(run.model, text, bool(wide)) as extra:
            cond = encode(text)
        groups = {}
        if word_plan and extra:
            from engine.models.h3.placing import place
            end = cond.embeds.shape[1]
            groups = concepts.locate(word_plan, text, place(run.model.tokenizer, text, end, verify=True),
                                     cond.token_tags, max(1, end-extra[0].shape[0]), end, skip)
        return cond, [cond.embeds, extra, None, groups]

    values["encode_read"] = encode_read

    def interpret(words, main):
        nonlocal basis, initial, changed, current, start, stop, different, applied
        initial = None
        reading = main_read if values.get("own_prompt", True) else values.get("chunk_read")
        if not main or values.get("prompt_dropped") or reading is None:
            return words
        prompt, taps, basis, groups = reading
        stop = prompt.shape[1]
        if words.shape[1] < stop or (basis is None and not taps):
            return words
        count = basis.shape[1] if basis is not None else min(stop - 1, taps[0].shape[0])
        if count <= 0:
            return words
        start = stop - count
        if basis is None:
            final = normalize(prompt[0, start:stop].to(words.device).float(), dim=-1)
            n = 6 if wide and len(taps) == 6 else 3
            delta = torch.cat([final - normalize(taps[i][-count:].to(final), dim=-1) for i in range(n)])
            taps.clear()
            projected = net.condition_proj(torch.cat([delta, torch.zeros_like(delta[:1])]).to(words)).float()
            basis = normalize((projected[:-1] - projected[-1]).view(n, count, -1), dim=-1)
            if n == 6:
                basis = independent(basis)
                if not bool(basis[3:].any()):
                    basis = basis[:3].clone()
            reading[2] = basis
        index = values.get("reading_index", 0) if vary else 0
        key = values.get("reading_index", 0), len(basis), basis.device
        if key not in draws:
            draws.clear()
            draw = torch.stack([evolve(axis, index, exploration) for axis in axes[:len(basis)//3]])
            direction, shifts = specialize(draw, count, groups, word_plan) if groups else (draw.flatten(), {})
            draws[key] = draw, direction.to(basis), shifts
        draw, direction, shifts = draws[key]
        old = words[0, start:stop]
        initial = change(old, basis, direction, strength)
        if not state.probing and not state.reading and changed is None:
            current = draw
            changed = (initial != old).any()
            if shifts:
                shared = change(old, basis, draw.flatten().to(basis), strength)
                different = (initial != shared).any(-1) & (initial != old).any(-1)
                applied = shifts
        if reader:
            initial = reader.apply(initial, not state.probing and not state.reading and not observations)
        result = words.clone()
        result[0, start:stop] = initial
        return result

    def observe(module, args, out):
        key = state.step, module
        if (initial is None or state.probing or state.reading or key in observations
                or state.step not in (0, state.steps // 2, state.steps - 1)):
            return
        shift = normalize(out[start:stop].float() - initial.to(out.device).float(), dim=-1)
        observations[key] = (basis.to(out.device) * shift).sum(-1).mean(-1)

    def capture_words():
        if accumulated:
            run.capture(concepts.KEYS, torch.tensor(list(accumulated), dtype=torch.long, device="cpu"))
            run.capture(concepts.DELTAS, torch.stack([total/n for total, n, _ in accumulated.values()]))

    def commit():
        nonlocal chunks, seen, changed, current, different, applied
        if pending:
            chunks += 1
            seen += len(observations)
            for name, data in pending.items():
                totals[name] = totals.get(name, 0.) + data
            for key, (shift, _, trained) in applied.items():
                total, n, _ = accumulated.get(key, (0., 0, False))
                accumulated[key] = (total + shift, n + 1, trained)
        applied, different = {}, None
        pending.clear()
        observations.clear()
        changed = current = None

    def save():
        if reader:
            reader.save()
        capture_words()
        summary = f", {len(accumulated)} distinct words varied" if accumulated else ""
        for name, data in totals.items():
            mean = data / chunks
            run.capture(name, torch.cat((axes.new_tensor([mode, strength, exploration]),
                                         normalize(mean[:3], dim=0), mean[3:])))
        if chunks:
            run.note(f"Steering applied, interpretation measured across {chunks} chunks, "
                     f"{seen} observations, one clip" + (", varying direction" if vary and exploration and chunks > 1 else "") + summary)

    values["commit_read"] = commit
    values["save_read"] = save

    def finish():
        nonlocal applied
        if not observations or not bool(changed):
            run.note("Learned interpretation skipped: no matching prompt changes")
            return False
        response = torch.stack([x.to(basis.device) for x in observations.values()]).mean(0).cpu()
        if not torch.isfinite(response).all():
            return False
        for name, axis, shift in zip((ROW, WIDE), current, response.view(-1, 3)):
            if "stream_chunk" in values:
                pending[name] = torch.cat((axis, shift))
            else:
                run.capture(name, torch.cat((axes.new_tensor([mode, strength, exploration]), axis, shift)))
        if different is not None:
            mask = different.cpu().tolist()
            applied = {k: v for k, v in applied.items() if any(mask[j] for j in v[1])}
            if "stream_chunk" not in values:
                accumulated.update({k: (v[0], 1, v[2]) for k, v in applied.items()})
                capture_words()
        count = run.learned.get("interpretation_ratings")
        history = f" from {count} rating{'s' if count != 1 else ''}" if isinstance(count, int) and count >= 0 else ""
        line = f"Learned interpretation{history}, strength {strength:.3f}, exploration {exploration:.3f}, {len(observations)} observations"
        if reader:
            line += reader.report()
            if "stream_chunk" not in values:
                reader.save()
        if run.settings.get("concepts"):
            guided = sum(bool(v[2]) for v in applied.values())
            line += f", words varied {len(applied)} ({guided} guided by ratings)"
        stats = run.learned.get("interpretation_stats")
        if isinstance(stats, dict):
            confidence, radius = stats.get("confidence"), stats.get("radius")
            if isinstance(confidence, (int, float)) and 0 <= confidence <= 1 and isinstance(radius, (int, float)) and 0 <= radius <= 2:
                line += f", direction confidence {confidence:.2f}, random weight {radius:.2f}"
            if "favorites" in stats:
                line += f", {int(stats['favorites'])} favorite directions"
            if len(basis) == 6:
                votes = int(stats.get("wide_ratings", 0))
                line += f", extra layers from {votes} rating{'s' if votes != 1 else ''}"
            elif wide:
                line += ", extra layers unavailable"
            motion = stats.get("motion_taste")
            if isinstance(motion, str) and motion.replace(" + ", "").replace(" ", "").isalnum() and len(motion) <= 32:
                line += f", motion taste {motion}"
        return line

    run.hooks.interpret = interpret
    for i in sorted({0, len(net.blocks) // 2, len(net.blocks) - 1}):
        run.hooks.additions.handles.append(net.blocks[i].register_forward_hook(observe))
    return finish
