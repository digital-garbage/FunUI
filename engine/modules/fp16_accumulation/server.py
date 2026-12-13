"""Turn PyTorch's fp16 accumulation on around every model call of the run, and put the old value back after each."""

import torch


def switch():
    """The torch.backends.cuda.matmul object that holds the flag, or None when this build has none."""
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    return matmul if hasattr(matmul, "allow_fp16_accumulation") else None


def sample(run) -> None:
    flag = switch()
    if flag is None or not torch.cuda.is_available():
        run.note("not used: this PyTorch or this machine has no fp16 accumulation, so the run goes on without it")
        return

    if getattr(run.hooks.state, "dtype", None) not in (None, torch.float16):
        run.note("not used: the run computes in bf16 or fp32 and this only changes half-precision (fp16) products; set precision to fp16 on the Model step in Settings ▸ Models & Pipeline")
        return

    def model_call(call, x, sigma, *rest):
        before = flag.allow_fp16_accumulation
        flag.allow_fp16_accumulation = True
        try:
            return call(x, sigma, *rest)
        finally:
            flag.allow_fp16_accumulation = before

    run.hooks.add("model_call", model_call)
    run.note("on: half-precision products add up in half precision")
