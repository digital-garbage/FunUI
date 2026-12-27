"""Scales on the token refiner's two additions and on the gates of the word rows, attached for the one run."""

import math

# The mod table of a block holds one row per (timestep, kind of row): kind 0 picture, 1 words, 2 sound.
KINDS, WORDS = 3, 1
GATES = (2, 5)                     # the attention gate and the MLP gate among the six tables of a block
THIRDS = ("early", "middle", "late")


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


def sample(run) -> None:
    net = run.model.denoiser
    handles = run.hooks.additions.handles          # taken off with every other addition when the run ends
    done = []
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
    run.note(", ".join(done) if done else "every slider is at 0, so nothing is changed")
