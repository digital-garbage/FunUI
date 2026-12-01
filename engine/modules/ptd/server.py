"""PTD on the run: the hop's experts ride beside the layers, the shared clock sets the shifts, Euler walks the hop times."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from engine.models.h3 import sampling as S
from . import adapters, schedule

_kept = {}           # the parsed file between runs: a new seed or prompt does not read gigabytes again (CPU tensors)


def parsed(path):
    stamp = (str(path), os.path.getmtime(path), os.path.getsize(path))
    if _kept.get("stamp") != stamp:
        _kept.clear()
        _kept.update(stamp=stamp, adapter=adapters.parse(path, label=Path(path).name))
    return _kept["adapter"]


class SharedClock(S.ModelSamplingAV):
    """Flow sampling for PTD: the picture's shift is 1 (the hop times ARE the noise levels), the sound's shift follows the hop,
    and the sound is not scaled."""

    audio_scale = property(lambda self: 1.0)


class Hops:
    """Which hop the run is in, and the factors and heads each hop brings."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.hop = 0

    def factors(self, e, device, dtype):
        a, b = e.a.to(device).to(dtype), e.b.to(device).to(dtype)
        if e.sa is not None:
            a = a * e.sa.to(device, dtype)[:, None]
        if e.sb is not None:
            b = b * e.sb.to(device, dtype)[:, None]
        return a, b

    def linear_hook(self, name):
        by_hop = self.adapter.bank[name]

        def hook(module, args, output):
            experts = by_hop[self.hop]
            x = args[0]
            dt = output.dtype
            x = x.to(dt)
            out = output.clone()
            for e in (e for e in experts if e.qkv_index is None):
                a, b = self.factors(e, x.device, dt)
                out = out + F.linear(F.linear(x, a), b)
            qkv = sorted((e for e in experts if e.qkv_index is not None), key=lambda e: e.qkv_index)
            if qkv:
                width = out.shape[-1] // 3
                for e in qkv:
                    a, b = self.factors(e, x.device, dt)
                    out = out.clone()
                    out[..., e.qkv_index * width:(e.qkv_index + 1) * width] += F.linear(F.linear(x, a), b)
            return out
        return hook

    def head_hook(self, name):
        def hook(module, args, output):
            weight, bias = self.adapter.heads[self.hop][name]
            x = args[0]
            return F.linear(x.to(output.dtype), weight.to(x.device, output.dtype), None if bias is None else bias.to(x.device, output.dtype))
        return hook

    def audio_clock(self, module, args, output):
        return output * torch.as_tensor(self.adapter.audio[self.hop], dtype=output.dtype, device=output.device)


def sample(run) -> None:
    sha = run.settings.get("adapter") or ""
    if not sha:
        raise ValueError("PTD: no adapter file is picked. Put one in the ptd folder and pick it.")
    path = Path(run.ctx.model_file(sha))
    adapter = parsed(path)
    denoiser = run.model.denoiser
    adapters.verify(adapter, denoiser)
    hops = Hops(adapter)
    handles = run.hooks.additions.handles
    for name in adapter.bank:
        handles.append(denoiser.get_submodule(name).register_forward_hook(hops.linear_hook(name)))
    if adapter.heads:
        for name in adapter.heads[0]:
            parent, _, attr = name.rpartition(".")
            handles.append(getattr(denoiser.get_submodule(parent), attr).register_forward_hook(hops.head_hook(name)))
    handles.append(denoiser.final_layer.audio_out.register_forward_hook(hops.audio_clock))

    own = SharedClock(shift=1.0, audio_shift=schedule.native_audio_shift(adapter.grid[0]))
    run.values["sampling"] = own
    grid = torch.tensor(adapter.grid, dtype=torch.float32)
    run.hooks.add("schedule", lambda sigmas: grid.to(device=sigmas.device, dtype=sigmas.dtype))
    from backend.sampling import steppers
    run.values["stepper_wrap"] = lambda fn: steppers.STEPPERS["euler"]
    state = run.hooks.state
    run.hooks.text_edits.append(lambda embeds: embeds)        # the prompt goes through the refiner at every call, so each hop's refiner experts run

    def model_call(call, x, sigma, *rest):
        if state.later_pass:
            raise ValueError("PTD runs one pass from noise: switch the second pass off.")
        i = min(max(int(state.step), 0), adapter.hops - 1)
        hops.hop = i
        own.audio_shift = schedule.native_audio_shift(adapter.grid[i])
        return call(x, sigma, *rest)

    run.hooks.add("model_call", model_call)
    run.note(f"{adapter.label}, {adapter.hops} hops, {'int8' if adapter.int8 else 'float'} {adapter.size / 2**30:.1f} GB; "
             "the chosen sampler and steps are not used")
