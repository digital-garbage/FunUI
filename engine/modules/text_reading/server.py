"""Words that remember the step before, and scales on the token refiner's additions and on the gates of
the word rows. Everything is attached for the one run."""

import math

import torch

# The mod table of a block holds one row per (timestep, kind of row): kind 0 picture, 1 words, 2 sound.
KINDS, WORDS = 3, 1
GATES = (2, 5)                     # the attention gate and the MLP gate among the six tables of a block
THIRDS = ("early", "middle", "late")
PICKED_UP = 2 / 3                  # how deep in the model the words are looked at: past the blocks that settle the action and the composition


def amount(settings, name) -> float:
    """A slider's value in -1..1; anything that is no number counts as 0."""
    try:
        value = float(settings.get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(-1.0, value)) if math.isfinite(value) else 0.0


def thirds(count: int):
    """The blocks of the first, middle and last third."""
    cuts = [round(count * i / 3) for i in range(4)]
    return [range(cuts[i], cuts[i + 1]) for i in range(3)]


def scale_output(factor):
    return lambda module, args, out: out * factor


def scale_word_gates(factor):
    def hook(module, args, out):
        out = list(out)
        for i in GATES:
            table = out[i].clone()
            table[WORDS::KINDS] *= factor
            out[i] = table
        return tuple(out)
    return hook


def recall(words, picked, share, tags=None):
    """`words` [1, L, C] turned toward `picked` [L, C], what each of them picked up; `share` 1 gives both an equal say. Every row keeps
    its length, so the model meets numbers of the size it knows. Rows that are no words (`tags` other than 1: pictures) stay."""
    old = words[0].float()
    new = picked.to(device=old.device, dtype=old.dtype)
    size = old.norm(dim=-1, keepdim=True)
    mixed = old + share * new * size / new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    mixed = mixed * size / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    use = torch.isfinite(mixed).all(-1, keepdim=True)
    if tags is not None:
        use &= (tags.to(old.device).view(-1, 1) == WORDS)
    return torch.where(use, mixed, old).to(words.dtype).unsqueeze(0)


def remember(run, net, share):
    """What the words picked up between the start of a step and `PICKED_UP` of its blocks goes into their start of the next step."""
    state, handles = run.hooks.state, run.hooks.additions.handles
    held = {"start": None, "new": None, "old": None, "used": 0}

    def begin(module, args):
        args = list(args)
        words, payload = args[3], args[4] if len(args) > 4 else None
        held["start"] = None
        if state.probing or state.reading:
            return None
        new, step = held["new"], state.step
        if step == 0:                                                       # a new clip, or the next chunk of a stream
            held["old"] = held["new"] = new = None
        if new is not None and new[0] < step:
            held["old"] = new
        old = held["old"]
        if old is not None and old[1].shape == words.shape[1:]:             # another text for this step has words of its own
            args[3] = words = recall(words, old[1], share, (payload or {}).get("text_token_tags"))
            held["used"] += 1
        held["start"] = words[0]
        return tuple(args)

    def look(module, args, out):
        start = held["start"]
        if start is not None:
            held["new"] = (state.step, out[:start.shape[0]].float() - start.float())      # the words are the first rows of the stream

    def report(i, x, denoised):
        if i == state.steps - 1:
            run.note(f"the words carried over what they picked up into {held['used']} model call(s)" if held["used"]
                     else "the words had no earlier step to remember")
            held.update(start=None, new=None, old=None, used=0)

    handles.append(net.register_forward_pre_hook(begin))
    handles.append(net.blocks[max(0, round(len(net.blocks) * PICKED_UP) - 1)].register_forward_hook(look))
    run.hooks.add("step_after", report)


def sample(run) -> None:
    net = run.model.denoiser
    handles = run.hooks.additions.handles          # taken off with every other addition when the run ends
    reading = getattr(run.model, "reading", "once")                 # done by the model's own run, before the modules of this station
    done = [{"twice": "the prompt was read twice", "imagine": "the prompt was read twice, imagining the scene",
             "at_once": "the prompt was read all words at once"}.get(reading, reading)] if reading != "once" else []
    if reading in ("twice", "imagine") and getattr(run.model, "unstamp", False):
        done.append("the repeat stamp was removed")
    memory = max(0.0, amount(run.settings, "memory"))
    if memory:
        remember(run, net, memory)
        done.append(f"words remember the last step at {memory:g}")
    translator = amount(run.settings, "translator")
    if translator:
        for block in net.token_refiner.blocks:
            for part in (block.attn, block.mlp):
                handles.append(part.register_forward_hook(scale_output(1.0 + translator)))
        done.append(f"translator {1.0 + translator:g}x")
    for name, blocks in zip(THIRDS, thirds(len(net.blocks))):
        dial = amount(run.settings, name)
        if not dial:
            continue
        for i in blocks:
            handles.append(net.blocks[i].adaln_proj.register_forward_hook(scale_word_gates(1.0 + dial)))
        done.append(f"words in the {name} blocks {1.0 + dial:g}x")
    run.note(", ".join(done) if done else "everything is at 0 or off, so nothing is changed")
