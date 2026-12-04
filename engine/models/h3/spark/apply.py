"""The adapter's LoRA beside the layers as forward hooks, with the role (main or context) switchable between passes."""

import torch
import torch.nn.functional as F

from .adapter import ROLES


class RoleLora:
    def __init__(self, adapter, strength=1.0):
        self.adapter = adapter
        self.strength = float(strength)
        self.role = "main"
        self.cache = {}

    def factors(self, role, name, like):
        key = (role, name, like.device, like.dtype)
        got = self.cache.get(key)
        if got is None:
            scale = self.adapter.scale * self.strength
            got = [(f.a.to(like.device, like.dtype), (f.b * scale).to(like.device, like.dtype), f.qkv_index) for f in self.adapter.lora[role][name]]
            self.cache[key] = got
        return got

    def hook(self, name):
        def run(module, args, output):
            if name not in self.adapter.lora[self.role]:
                return output
            x = args[0]
            out = output.clone() if output.requires_grad else output
            width = out.shape[-1] // 3
            for a, b, qkv in self.factors(self.role, name, out):
                h = F.linear(F.linear(x.to(a.dtype), a), b)
                if qkv is None:
                    out = out + h
                else:
                    out[..., qkv * width:(qkv + 1) * width] += h
            return out
        return run

    def install(self, denoiser, handles):
        """Hook every layer either role touches (a layer one role lacks is left alone while that role runs)."""
        names = set()
        for role in ROLES:
            names |= set(self.adapter.lora[role])
        for name in sorted(names):
            handles.append(denoiser.get_submodule(name).register_forward_hook(self.hook(name)))
        return len(names)
