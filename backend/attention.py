"""The attention functions a backend can run for a model: PyTorch's own, and SageAttention or FlashAttention where they are installed.

Each takes q, k, v as [batch, heads, tokens, head_dim] and gives the same layout back, so a model's attention hook can wrap any
of them. A function that cannot take a call (a type it was not made for, a head size it does not do) hands it to PyTorch's.
"""

import importlib.util
import logging

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)
SDPA = "sdpa"
HALF = (torch.float16, torch.bfloat16)
IMPORTS = {"sage": ("sageattention", "sageattn"), "flash": ("flash_attn", "flash_attn_func")}


def _present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def supports_optional(device: torch.device) -> bool:
    return bool(device.type == "cuda" and torch.cuda.is_available()
                and torch.cuda.get_device_capability(device)[0] >= 8)


def available(device: torch.device) -> list:
    """The attention providers this machine can run, PyTorch's first."""
    choices = [SDPA]
    try:
        import comfy_kitchen
        if callable(getattr(comfy_kitchen, "int8_attention", None)) and comfy_kitchen.int8_attention_is_available(device):
            choices.append("comfy_kitchen")
    except (ImportError, AttributeError, RuntimeError, OSError):
        pass
    if not supports_optional(device):
        return choices
    return [*choices, *(name for name, (module, _) in IMPORTS.items() if _present(module))]


def sdpa(q, k, v, info=None):
    return F.scaled_dot_product_attention(q, k, v)


def fit_bias(bias, k):
    """`bias` [1, 1, 1, S] for the keys `k`: rows a hook appended after the model's own (stored history) get none."""
    return bias if bias.shape[-1] == k.shape[2] else F.pad(bias, (0, k.shape[2] - bias.shape[-1]))


def needs_dense(info) -> bool:
    """True when a call carries something only full attention can honour: weighted words (`key_bias`) or a limited window
    (`windowed`). A hook that answers with a sparse kernel of its own passes such a call on."""
    return bool(info) and (info.get("key_bias") is not None or bool(info.get("windowed")))


def with_bias(inner):
    """`inner`, except that a call whose info has a `key_bias` runs PyTorch's attention with it. This is the innermost step, so
    every hook has had its say on the queries and keys before the words are weighted."""
    def run(q, k, v, info=None):
        bias = (info or {}).get("key_bias")
        if bias is None:
            return inner(q, k, v, info)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=fit_bias(bias, k))
    return run


def _plain(q, k, v) -> bool:
    """A call only PyTorch's attention takes: mixed or wide types, a tensor off the card, or a head size the kernels do not do."""
    return not (q.dtype in HALF and q.dtype == k.dtype == v.dtype and q.is_cuda and q.shape[-1] % 8 == 0)


_failed = set()
WHY = {}                    # name -> why it gave way, for the note of the run that asked for it


def _guarded(name, fast):
    """`fast` for the calls it can take; PyTorch's for the rest, and for good once the kernel has failed (said once in the log)."""
    def run(q, k, v, info=None):
        if name in _failed or _plain(q, k, v):
            return sdpa(q, k, v)
        try:
            return fast(q, k, v)
        except Exception as exc:                          # noqa: BLE001 -- a kernel this card or build cannot run costs speed, not the run
            if "OutOfMemory" in type(exc).__name__:
                log.warning("%s attention: the card was full, this call uses PyTorch's attention", name)
                return sdpa(q, k, v)                      # a full card is not a broken kernel: it is tried again next call
            _failed.add(name)
            WHY[name] = f"{type(exc).__name__}: {exc}"
            log.warning("%s attention failed (%s: %s); PyTorch's attention from here on", name, type(exc).__name__, exc)
            return sdpa(q, k, v)
    return run


def _sage_call(q, k, v):
    from sageattention import sageattn
    if q.shape[-1] not in (64, 96, 128):
        return sdpa(q, k, v)
    return sageattn(q, k, v, tensor_layout="HND", is_causal=False)


def _flash_call(q, k, v):
    from flash_attn import flash_attn_func
    if q.shape[-1] > 256:
        return sdpa(q, k, v)
    return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def _kitchen_call(q, k, v):
    import comfy_kitchen
    return comfy_kitchen.int8_attention(q, k, v)


_sage, _flash = _guarded("sage", _sage_call), _guarded("flash", _flash_call)
_kitchen = _guarded("comfy_kitchen", _kitchen_call)


FUNCTIONS = {SDPA: sdpa, "sage": _sage, "flash": _flash, "comfy_kitchen": _kitchen}


def function(name: str):
    """The attention function of a provider; PyTorch's for a name this build does not know."""
    return FUNCTIONS.get(name or SDPA, sdpa)
