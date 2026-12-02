"""Compile each block of the denoiser with torch.compile, and take it back off if the compiler fails."""

import logging

import torch

log = logging.getLogger(__name__)
_COMPILER = ("torch._dynamo", "torch._inductor", "torch.fx")


def usable():
    """Why compiling cannot run here, or None."""
    if not hasattr(torch.nn.Module, "compile"):
        return "this PyTorch has no module compile (needs 2.2 or newer)"
    if not torch.cuda.is_available():
        return "there is no NVIDIA card"
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return "Triton is not installed on the backend"
    return None


def blocks_of(model):
    return list(getattr(getattr(model, "denoiser", None), "blocks", None) or [])


def compile_blocks(blocks) -> int:
    """Compile each block that is not yet; the blocks share one compiled program (their weights are inputs, not constants)."""
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)       # two stages = two sizes, per block kind
    n = 0
    for b in blocks:
        if not getattr(b, "_funui_compiled", False):
            b.compile(dynamic=False)
            b._funui_compiled = True
            n += 1
    return n


def uncompile(blocks) -> None:
    for b in blocks:
        if getattr(b, "_funui_compiled", False):
            b._compiled_call_impl = None
            b._funui_compiled = False


def load(run) -> None:
    blocks = blocks_of(run.model)
    if not run.settings.get("enabled"):
        uncompile(blocks)
        return
    why = usable()
    if why or not blocks:
        run.note(f"not used: {why or 'this model has no blocks to compile'}, so the run goes on without it")
        uncompile(blocks)
        return
    fresh = compile_blocks(blocks)

    def model_call(call, x, sigma, *rest):
        try:
            return call(x, sigma, *rest)
        except Exception as exc:  # noqa: BLE001
            if not type(exc).__module__.startswith(_COMPILER):
                raise
            log.warning("compile failed", exc_info=True)
            uncompile(blocks)
            run.note(f"the compiler failed ({type(exc).__name__}); this run goes on without it")
            return call(x, sigma, *rest)

    run.hooks.add("model_call", model_call)
    run.note(("on: the blocks compile on their first use at each picture size, so the first steps are slow" if fresh
              else "on: the blocks are compiled already"))
