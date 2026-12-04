"""The adapter's LoRA beside the layers as forward hooks.

Two roles: the main set works on the rows being denoised (and the text), the context set on the rows that are finished chunks laid in
front of the new one (the authors' "per role" conditioning). A hook either follows the rows of the running call (`role = None`, the
layout comes from `layout_of()`), or forces one role for every row (tests, and a pass that is all one thing).
"""

import torch
import torch.nn.functional as F

from .adapter import ROLES

CONTEXT_KINDS = ("cond", "cond_audio")


def row_roles(layout):
    """[(start, stop, role)] over the call's rows: finished chunks (and their sound) are context, everything else main."""
    out = []
    for a, b, kind in layout.segments:
        role = "context" if kind in CONTEXT_KINDS else "main"
        if out and out[-1][2] == role and out[-1][1] == a:
            out[-1] = (out[-1][0], b, role)
        else:
            out.append((a, b, role))
    return out


class RoleLora:
    def __init__(self, adapter, strength=1.0, layout_of=None):
        self.adapter = adapter
        self.strength = float(strength)
        self.role = "main"             # "main" or "context" for every row; None follows the rows of the running call
        self.layout_of = layout_of
        self.cache = {}
        self.plans = {}

    def factors(self, role, name, like):
        key = (role, name, like.device, like.dtype)
        got = self.cache.get(key)
        if got is None:
            scale = self.adapter.scale * self.strength
            got = [(f.a.to(like.device, like.dtype), (f.b * scale).to(like.device, like.dtype), f.qkv_index) for f in self.adapter.lora[role].get(name, [])]
            self.cache[key] = got
        return got

    def _ranges(self, rows):
        if self.role is not None:
            return [(0, rows, self.role)]
        layout = self.layout_of() if self.layout_of else None
        if layout is None or layout.seq_len != rows:
            return [(0, rows, "main")]
        plan = self.plans.get(id(layout))
        if plan is None:
            self.plans.clear()
            plan = self.plans[id(layout)] = row_roles(layout)
        return plan

    def hook(self, name):
        def run(module, args, output):
            x = args[0]
            out = output.clone() if output.requires_grad else output
            width = out.shape[-1] // 3
            for a, b, role in self._ranges(x.shape[0]):
                for fa, fb, qkv in self.factors(role, name, out):
                    h = F.linear(F.linear(x[a:b].to(fa.dtype), fa), fb).to(out.dtype)
                    if qkv is None:
                        out[a:b] += h
                    else:
                        out[a:b, qkv * width:(qkv + 1) * width] += h
            return out
        return run

    def install(self, denoiser, handles):
        """Hook every layer either role touches. Returns how many."""
        names = set()
        for role in ROLES:
            names |= set(self.adapter.lora[role])
        for name in sorted(names):
            handles.append(denoiser.get_submodule(name).register_forward_hook(self.hook(name)))
        return len(names)
