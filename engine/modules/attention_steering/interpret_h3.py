"""One positive reading, three depths, one change after H3's token refiner."""
from contextlib import ExitStack, contextmanager

import torch
from torch.nn.functional import normalize

from .interpretation import ROW, READINGS


@contextmanager
def collect(model, text):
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
                for index, fraction in enumerate((.2, .6, .9)):
                    layer = layers[int(len(layers) * fraction)]
                    stack.callback(layer.register_forward_pre_hook(take(index)).remove)
        yield depths


def change(words, basis, direction, strength):
    """Rotate each row toward its sampled direction, preserving its original length."""
    old = words.float()
    size = old.norm(dim=-1, keepdim=True)
    axis = (basis * direction[:, None, None]).sum(0)
    along = normalize(old, dim=-1)
    tangent = axis - (axis * along).sum(-1, keepdim=True) * along
    new = size * normalize(along + strength * normalize(tangent, dim=-1), dim=-1)
    return torch.where(torch.isfinite(new).all(-1, keepdim=True), new, old).to(words)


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
    basis = initial = None
    observations = {}
    changed = None
    count = stop - start

    def interpret(words, main):
        nonlocal basis, initial, changed
        initial = None
        if not main or values.get("prompt_dropped") or not values.get("own_prompt", True) or words.shape[1] < stop:
            return words
        if basis is None:
            # Use the same projection as H3, subtracting the projected zero
            # to remove its bias. No additional reader or denoiser pass.
            final = normalize(values["prompt"][0, start:stop].to(words.device).float(), dim=-1)
            delta = torch.cat([final - normalize(depths[i][-count:].to(final), dim=-1) for i in range(3)])
            depths.clear()
            projected = net.condition_proj(torch.cat([delta, torch.zeros_like(delta[:1])]).to(words)).float()
            basis = normalize((projected[:-1] - projected[-1]).view(3, count, -1), dim=-1)
        old = words[0, start:stop]
        initial = change(old, basis, basis.new_tensor(plan[2:]), strength)
        if changed is None:
            changed = (initial != old).any()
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

    def finish():
        if not observations or not bool(changed):
            run.note("Learned interpretation skipped: no matching prompt changes")
            return False
        response = torch.stack([x.to(basis.device) for x in observations.values()]).mean(0).cpu()
        if not torch.isfinite(response).all():
            return False
        run.capture(ROW, torch.cat([torch.tensor([mode, *plan], dtype=torch.float32, device="cpu"), response]))
        count = run.learned.get("interpretation_ratings")
        history = f" from {count} rating{'s' if count != 1 else ''}" if isinstance(count, int) and count >= 0 else ""
        line = f"Learned interpretation{history}, strength {strength:.3f}, exploration {exploration:.3f}, {len(observations)} observations"
        stats = run.learned.get("interpretation_stats")
        if isinstance(stats, dict):
            confidence, radius = stats.get("confidence"), stats.get("radius")
            if isinstance(confidence, (int, float)) and 0 <= confidence <= 1 and isinstance(radius, (int, float)) and 0 <= radius <= 2:
                line += f", direction confidence {confidence:.2f}, random weight {radius:.2f}"
            motion = stats.get("motion_taste")
            if isinstance(motion, str) and motion.replace(" + ", "").replace(" ", "").isalnum() and len(motion) <= 32:
                line += f", motion taste {motion}"
        return line

    run.hooks.interpret = interpret
    for i in sorted({0, len(net.blocks) // 2, len(net.blocks) - 1}):
        run.hooks.additions.handles.append(net.blocks[i].register_forward_hook(observe))
    return finish
