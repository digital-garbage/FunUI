"""Real checks of the machine the backend runs on: they run things, they do not guess from names.

Each row is {"level": "ok" | "warn" | "fail", "text": ...}. Slow ones (a test encode) have a short timeout and never raise.
"""

import importlib
import importlib.util
import shutil
import subprocess
from typing import List


SHOWN = {"comfy_kitchen": "compiled kernels"}          # the package's import name is not what the page calls it


def _row(level: str, text: str, fix: str = "") -> dict:
    """`fix`: what backend.encoder_fix can install to mend it; named only where it can on this machine."""
    if fix:
        from . import encoder_fix
        if encoder_fix.can_fix(fix):
            return {"level": level, "text": text, "fix": fix}
    return {"level": level, "text": text}


def _run(cmd, timeout=20, answer="stderr"):
    """(exit code, what it said): `answer` names the stream that holds what is asked, the other one is read when it is empty."""
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return done.returncode, ((done.stdout or done.stderr) if answer == "stdout" else (done.stderr or done.stdout) or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def _encode_test(ffmpeg: str, encoder: str, *options: str):
    """Encode eight small frames with `encoder`: (works, why not)."""
    code, said = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=256x256:r=24", "-frames:v", "8",
                       "-c:v", encoder, "-pix_fmt", "yuv420p", *options, "-f", "null", "-"])
    return code == 0, " | ".join(l.strip() for l in said.splitlines() if l.strip())[-500:]


def _timed(fn, runs: int = 3) -> float:
    """Milliseconds a call takes on the card (best of `runs`, after one warm-up), the work finished before the clock stops."""
    import time
    import torch
    fn()
    torch.cuda.synchronize()
    best = 1e30
    for _ in range(runs):
        began = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - began)
    return best * 1000.0


def kitchen_backends() -> str:
    """Which of comfy-kitchen's kernel backends work here, and why not for the ones that do not. When the CUDA one is out, its fused kernels (FP4,
    MXFP8, attention) quietly run as plain torch code instead, which is slower: the reason is the thing to read."""
    try:
        import comfy_kitchen as ck
        got = ck.list_backends()
    except Exception as exc:  # noqa: BLE001
        return f"the compiled kernel backends could not be listed ({type(exc).__name__}: {exc})"
    parts = []
    for name in ("cuda", "triton", "eager"):
        info = got.get(name) or {}
        parts.append(f"{name} {'ok' if info.get('available') else 'not available: ' + str(info.get('unavailable_reason') or '?')[:140]}")
    return "Compiled kernels: " + "; ".join(parts)


def _fp4_layer(k: int, n: int):
    """One NVFP4 layer of random weights, the way the fp4 first stage holds them, or None where the FP4 kernels are not here."""
    import torch
    try:
        from backend import quant
        if not quant.fp4_fast(torch.device("cuda")):
            return None
        packed, blocks, scale = quant.quantize_nvfp4(torch.randn(n, k, dtype=torch.bfloat16, device="cuda"))
        layer = quant.NVFP4Linear(k, n, False, False, device="meta")
        layer.weight, layer.weight_scale, layer.weight_scale_2 = packed, blocks, scale
        return layer
    except Exception:  # noqa: BLE001 -- no fp4 row, the rest still prints
        return None


def kernel_speed() -> List[dict]:
    """How fast the card does the three things a sampling step is made of, on this torch build: an int8 matmul, a bf16 matmul and attention,
    at the token counts of a short and a long clip. Run on request (it takes a few seconds and uses a few GB of the card): the same table on two
    torch builds says whether the build or the clip is what changed."""
    import torch
    rows: List[dict] = []
    if not torch.cuda.is_available():
        return [_row("warn", "There is no graphics card to time.")]
    free, _total = torch.cuda.mem_get_info()
    if free < 14 << 30:
        rows.append(_row("warn", f"{free / 2**30:.0f} GB of the card is free: the longest clip needs about 14 GB, so its rows may be missing."))
    rows.append(_row("ok", f"Timing on {torch.cuda.get_device_name(0)}, torch {torch.__version__} (CUDA {torch.version.cuda})."))
    if importlib.util.find_spec("comfy_kitchen") is not None:
        text = kitchen_backends()
        rows.append(_row("ok" if "cuda ok" in text else "warn", text))
    k = n = 7168
    heads, dim = 56, 128
    for tokens in (20000, 60000, 120000):
        try:
            a8 = torch.randint(-100, 100, (tokens, k), dtype=torch.int8, device="cuda")
            b8 = torch.randint(-100, 100, (k, n), dtype=torch.int8, device="cuda")
            ms = _timed(lambda: torch._int_mm(a8, b8))
            rows.append(_row("ok", f"{tokens} tokens, int8 matmul: {ms:.1f} ms ({2 * tokens * k * n / ms / 1e9:.0f} TOPS)"))
            del a8, b8
            a16 = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
            b16 = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
            ms = _timed(lambda: a16 @ b16)
            rows.append(_row("ok", f"{tokens} tokens, bf16 matmul: {ms:.1f} ms ({2 * tokens * k * n / ms / 1e9:.0f} TFLOPS)"))
            del a16, b16
            fp4 = _fp4_layer(k, n)
            if fp4 is not None:
                x = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
                ms = _timed(lambda: fp4(x))
                rows.append(_row("ok", f"{tokens} tokens, fp4 matmul (compiled kernel, input cut to fp4 too): {ms:.1f} ms ({2 * tokens * k * n / ms / 1e9:.0f} TOPS)"))
                del x
            q = torch.randn(1, heads, tokens, dim, dtype=torch.bfloat16, device="cuda")
            ms = _timed(lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q))
            rows.append(_row("ok", f"{tokens} tokens, attention ({heads} heads): {ms:.0f} ms ({4 * heads * tokens * tokens * dim / ms / 1e9:.0f} TFLOPS)"))
            del q
        except Exception as exc:  # noqa: BLE001 -- a size that does not fit is a row, not a failure
            rows.append(_row("warn", f"{tokens} tokens: {type(exc).__name__}: {str(exc)[:120]}"))
        torch.cuda.empty_cache()
    return rows


COMPILED_IMPORTS = ("comfy_kitchen", "triton", "xformers", "flash_attn", "sageattention", "sageattn3", "bitsandbytes", "onnxruntime", "llama_cpp", "torchvision", "spandrel")


def _import_probe(name: str):
    """Import `name` in a fresh process (a bad binary can crash the process, so never in this one): (ok, the last line of what it said)."""
    import sys
    code, said = _run([sys.executable, "-c", f"import {name}"], 90)
    return code == 0, (said.splitlines()[-1][:200] if said else "")


def compat_rows() -> List[dict]:
    """Whether the installed packages fit this torch: the ones built against torch or one CUDA major are imported in a clean process, pip's own
    dependency check is read, and packages made for another CUDA major than torch's are named."""
    import sys
    rows: List[dict] = []
    try:
        import torch
        cuda = str(torch.version.cuda or "")
        rows.append(_row("ok", f"Checking the packages against torch {torch.__version__}" + (f" (CUDA {cuda})." if cuda else ".")))
    except Exception:  # noqa: BLE001
        return rows
    for name in COMPILED_IMPORTS:
        if importlib.util.find_spec(name) is None:
            continue
        ok, why = _import_probe(name)
        rows.append(_row("ok", f"{SHOWN.get(name, name)} loads with this torch.") if ok else _row("fail", f"{SHOWN.get(name, name)} is installed but does not load with this torch: {why}"))
    try:
        from core import torch_swap
        risky = torch_swap.at_risk()
    except Exception:  # noqa: BLE001
        risky = []
    major = cuda.split(".")[0]
    for pkg in risky:
        found = __import__("re").search(r"cu(?:da)?-?(1\d)", pkg.lower())
        if found and major and found.group(1) != major:
            rows.append(_row("warn", f"{pkg} is built for CUDA {found.group(1)} but torch uses CUDA {major}: it needs a build for CUDA {major}."))
    code, said = _run([sys.executable, "-m", "pip", "check"], 60, "stdout")
    if code != 0 and said:
        for line in said.splitlines()[:12]:
            rows.append(_row("warn", f"pip check: {line.strip()[:200]}"))
    else:
        rows.append(_row("ok", "pip check finds no package asking for a version that is not installed."))
    return rows


def _gpu_library_missing() -> str:
    """The driver library NVENC lives in, when this machine cannot load it ("" when it can, or there is no saying)."""
    import ctypes
    import sys
    if sys.platform != "linux":
        return ""
    try:
        ctypes.CDLL("libnvidia-encode.so.1")
        return ""
    except OSError:
        return "libnvidia-encode.so.1"


def _gpu_encoder_rows() -> List[dict]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    ok, why = _encode_test(ffmpeg, "h264_nvenc")
    if ok:
        return [_row("ok", "The GPU video encoder (NVENC) works.")]
    gone = _gpu_library_missing()
    if gone:
        why = (f"{gone} is missing. It is part of NVIDIA's driver: this host does not pass its video encoder into the machine. "
               "Rent one that does (video capability), or keep saving on the CPU.")
    return [_row("warn", f"The GPU video encoder (NVENC) does not start, so videos are saved on the CPU (slower): {why}", "nvenc" if gone else "")]


def encoding_rows(gpu: bool = True) -> List[dict]:
    """What saving a video needs: ffmpeg, its encoders and, with `gpu`, the graphics card's encoder."""
    rows: List[dict] = []
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        rows.append(_row("fail", "ffmpeg is not installed on the backend: videos cannot be saved. Install it (apt install ffmpeg).", "ffmpeg"))
    else:
        code, said = _run([ffmpeg, "-version"], 10)
        rows.append(_row("ok", " ".join(said.split()[:3]) if said.startswith("ffmpeg version ") else "ffmpeg found"))
        ok, why = _encode_test(ffmpeg, "libx264")
        rows.append(_row("ok" if ok else "fail", "The CPU video encoder (x264) works." if ok else f"The CPU video encoder (x264) failed: {why}"))
        for name, encoder, options in (("H.265", "libx265", ()), ("AV1", "libsvtav1", ("-svtav1-params", "tune=0"))):
            ok, why = _encode_test(ffmpeg, encoder, *options)
            rows.append(_row("ok", f"The CPU encoder for {name} works.") if ok else
                        _row("warn", f"This ffmpeg cannot write {name} on the CPU: where the graphics card cannot write it either, such videos are saved as H.264. {why}"))
    if gpu:
        try:
            import torch
            if torch.cuda.is_available():
                rows.extend(_gpu_encoder_rows())
        except Exception:  # noqa: BLE001 -- torch's own trouble has its row in the full check
            pass
    return rows


def collect(speed: bool = False) -> List[dict]:
    if speed:
        return kernel_speed()
    rows: List[dict] = encoding_rows(gpu=False)
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception as exc:  # noqa: BLE001
        rows.append(_row("fail", f"torch does not load: {exc}"))
        return rows
    rows.append(_row("ok", f"torch {torch.__version__}" + (f" (CUDA {torch.version.cuda})" if cuda else " (no GPU)")))
    if cuda:
        try:
            free, total = torch.cuda.mem_get_info()
            rows.append(_row("ok" if free > 8 << 30 else "warn", f"Graphics memory: {free / 2**30:.0f} of {total / 2**30:.0f} GB free."
                             + ("" if free > 8 << 30 else " Something else is using the card.")))
        except Exception:  # noqa: BLE001
            pass
        rows.extend(_gpu_encoder_rows())
    for name, need, note in (("safetensors", True, ""), ("transformers", True, ""), ("gguf", True, "GGUF models need it"), ("torchsde", True, "some samplers need it"),
                             ("scipy", True, "some samplers need it"), ("triton", False, "the Triton attention kernels need it (NVIDIA only)"),
                             ("comfy_kitchen", False, "the compiled attention kernel and MXFP8 need it")):
        if importlib.util.find_spec(name) is None:
            rows.append(_row("fail" if need else "warn", f"The Python package {SHOWN.get(name, name)} is not installed" + (f" ({note})." if note else ".")))
            continue
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "")
        except Exception as exc:  # noqa: BLE001
            rows.append(_row("fail" if need else "warn", f"The Python package {SHOWN.get(name, name)} is installed but does not load: {exc}"))
            continue
        if name == "comfy_kitchen":
            text = kitchen_backends()
            rows.append(_row("ok" if "cuda ok" in text or not cuda else "warn", text))
            try:
                has = bool(module.sol_attn_is_available())
            except Exception:  # noqa: BLE001
                has = False
            rows.append(_row("ok" if has else "warn", f"Compiled kernel package {version}".strip() + ": " + ("the sol-attn kernel is available." if has else "the sol-attn kernel is not available here (needs 0.2.32 or newer built for this GPU): SLA runs the Triton kernel.")))
        else:
            rows.append(_row("ok", f"{name} {version}".strip()))
    try:
        from core import addons
        data = addons._read() or {}
        wanted, failed = addons._wanted(data or None), data.get("failed") or {}
        for a in addons.ADDONS:
            if a["id"] not in wanted or not a["offered"]():
                continue
            if addons._present(a):
                rows.append(_row("ok", f"Add-on {a['title']} is installed."))
            elif a["id"] in failed:
                rows.append(_row("fail", f"Add-on {a['title']} could not be installed: {failed[a['id']]}"))
            else:
                rows.append(_row("warn", f"Add-on {a['title']} is switched on and is being installed now. FunUI asks before restarting when the install is finished."))
    except Exception:  # noqa: BLE001
        pass
    if cuda:
        rows.extend(compat_rows())
    return rows
