"""Real checks of the machine the backend runs on: they run things, they do not guess from names.

Each row is {"level": "ok" | "warn" | "fail", "text": ...}. Slow ones (a test encode) have a short timeout and never raise.
"""

import importlib
import importlib.util
import shutil
import subprocess
from typing import List


def _row(level: str, text: str) -> dict:
    return {"level": level, "text": text}


def _run(cmd, timeout=20):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return done.returncode, (done.stderr or done.stdout or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def _encode_test(ffmpeg: str, encoder: str):
    """Encode eight small frames with `encoder`: (works, why not)."""
    code, said = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=256x256:r=24", "-frames:v", "8",
                       "-c:v", encoder, "-pix_fmt", "yuv420p", "-f", "null", "-"])
    return code == 0, " | ".join(l.strip() for l in said.splitlines() if l.strip())[-500:]


def collect() -> List[dict]:
    rows: List[dict] = []
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        rows.append(_row("fail", "ffmpeg is not installed on the backend: videos cannot be saved. Install it (apt install ffmpeg)."))
    else:
        code, said = _run([ffmpeg, "-version"], 10)
        rows.append(_row("ok", "ffmpeg: " + (said.splitlines()[0][:60] if said else "found")))
        ok, why = _encode_test(ffmpeg, "libx264")
        rows.append(_row("ok" if ok else "fail", "The CPU video encoder (x264) works." if ok else f"The CPU video encoder (x264) failed: {why}"))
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
        if ffmpeg:
            ok, why = _encode_test(ffmpeg, "h264_nvenc")
            rows.append(_row("ok", "The GPU video encoder (NVENC) works.") if ok else
                        _row("warn", f"The GPU video encoder (NVENC) does not start, so videos are saved on the CPU (slower): {why}"))
    for name, need, note in (("safetensors", True, ""), ("transformers", True, ""), ("gguf", True, "GGUF models need it"), ("torchsde", True, "some samplers need it"),
                             ("scipy", True, "some samplers need it"), ("triton", False, "the Triton attention kernels need it (NVIDIA only)"),
                             ("comfy_kitchen", False, "SLA's sol-attn engine and MXFP8 need it")):
        if importlib.util.find_spec(name) is None:
            rows.append(_row("fail" if need else "warn", f"The Python package {name} is not installed" + (f" ({note})." if note else ".")))
            continue
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "")
        except Exception as exc:  # noqa: BLE001
            rows.append(_row("fail" if need else "warn", f"The Python package {name} is installed but does not load: {exc}"))
            continue
        if name == "comfy_kitchen":
            try:
                has = bool(module.sol_attn_is_available())
            except Exception:  # noqa: BLE001
                has = False
            rows.append(_row("ok" if has else "warn", f"comfy-kitchen {version}".strip() + ": " + ("its sol_attn kernel is available." if has else "its sol_attn kernel is not available here (needs 0.2.32+ built for this GPU): SLA runs the Triton kernel.")))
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
                rows.append(_row("warn", f"Add-on {a['title']} is switched on but not installed yet: restart the backend to install it."))
    except Exception:  # noqa: BLE001
        pass
    return rows
