"""Compile each block of the denoiser with torch.compile, and take it back off if the compiler fails."""

import logging
import os
import traceback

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


def _cache_folder() -> None:
    """The compiler's files go in the backend's own data folder, made now, so a cleaned /tmp cannot take the place away mid-run."""
    if os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        folder = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    else:
        from backend import datadir
        folder = os.path.join(str(datadir.path()), "inductor")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = folder
    os.makedirs(folder, exist_ok=True)


def from_compiler(exc: BaseException) -> bool:
    """Whether the error came out of the compiler: its own error types, or a plain file error raised while it wrote its files."""
    if type(exc).__module__.startswith(_COMPILER):
        return True
    return any("torch/_inductor" in f.filename.replace("\\", "/") for f in traceback.extract_tb(exc.__traceback__))


_PIECES = ("_rms_rope", "_mod_scale_shift", "_mod_gate")       # the block's small tensor-only steps; the matmuls and the attention hooks stay as they are


def dit_module():
    from engine.models.h3 import dit
    return dit


def compile_pieces() -> int:
    """Compile the block's elementwise steps (norm and rope, modulate, gate) as fused kernels. The blocks themselves are not compiled:
    their attention hook and the quantized layers are not traceable, and a compiled block would recompile for every block index."""
    import torch._dynamo
    _cache_folder()
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    dit = dit_module()
    done = getattr(dit, "_funui_originals", None)
    if done is not None:
        return 0
    dit._funui_originals = {name: getattr(dit, name) for name in _PIECES}
    for name in _PIECES:
        setattr(dit, name, torch.compile(dit._funui_originals[name], dynamic=True))       # one compile for every size: Two stages changes the shape at the stage change, and a static compile would be paid again there
    return len(_PIECES)


def uncompile() -> None:
    dit = dit_module()
    for name, fn in (getattr(dit, "_funui_originals", None) or {}).items():
        setattr(dit, name, fn)
    dit._funui_originals = None


def load(run) -> None:
    if not run.settings.get("enabled"):
        uncompile()
        return
    why = usable()
    if why:
        run.note(f"not used: {why}, so the run goes on without it")
        uncompile()
        return
    fresh = compile_pieces()

    def model_call(call, x, sigma, *rest):
        try:
            return call(x, sigma, *rest)
        except Exception as exc:  # noqa: BLE001
            if not from_compiler(exc):
                raise
            log.warning("compile failed", exc_info=True)
            uncompile()
            run.note(f"the compiler failed ({type(exc).__name__}); this run goes on without it")
            return call(x, sigma, *rest)

    run.hooks.add("model_call", model_call)
    run.note(("on: the norm, rope and modulation steps of every block compile on first use, so the first steps are slow"
              if fresh else "on: those steps are compiled already"))
