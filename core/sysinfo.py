"""Host facts for the About section -- the machine ComfyUI runs on, not the
browser's.

That distinction is the whole point on a rental: the frontend already knows
the laptop it is displayed on, and nobody cares. What matters is the box doing
the sampling -- which GPU, how much VRAM, which torch, how much disk is left
for outputs.

Everything here is best-effort and individually guarded: a missing probe
returns None and the panel renders a dash. Nothing in this module may raise,
because About is the one screen that should still work when the rest of the
install is broken.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

from . import config


def _bytes_gb(n):
    """Bytes -> GB as a float, using the 1024 base the OS's own About panels use."""
    try:
        return round(float(n) / (1024 ** 3), 2)
    except Exception:
        return None


def _cpu_name():
    """A human CPU model string. platform.processor() is famously empty on Linux and
    just 'arm' on Apple silicon, so ask the OS directly first."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=3)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        elif sys.platform.startswith("linux"):
            cpuinfo_path = "/proc/cpuinfo"
            if os.path.exists(cpuinfo_path):
                with open(cpuinfo_path, errors="replace") as f:
                    for line in f:
                        if line.lower().startswith("model name"):
                            return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or None


def _cpu():
    info = {"name": _cpu_name(), "arch": platform.machine() or None,
            "cores": None, "threads": os.cpu_count()}
    try:
        import psutil  # a ComfyUI requirement, so normally present
        info["cores"] = psutil.cpu_count(logical=False)
        info["threads"] = psutil.cpu_count(logical=True) or info["threads"]
    except Exception:
        pass
    return info


def _memory():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": _bytes_gb(vm.total), "available_gb": _bytes_gb(vm.available)}
    except Exception:
        pass
    try:  # Linux without psutil: the kernel's own numbers
        with open("/proc/meminfo") as fh:
            kb = {line.split(":")[0]: int(line.split()[1]) for line in fh if ":" in line and line.split()[1:2]}
        return {"total_gb": _bytes_gb(kb["MemTotal"] * 1024), "available_gb": _bytes_gb(kb["MemAvailable"] * 1024)}
    except Exception:
        pass
    try:  # stdlib fallback (macOS)
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return {"total_gb": _bytes_gb(total), "available_gb": None}
    except Exception:
        return {"total_gb": None, "available_gb": None}


def _gpus():
    """Every visible CUDA/ROCm device. Empty list on a CPU-only box (the local Mac)."""
    out = []
    try:
        import torch
        if not torch.cuda.is_available():
            return out
        for i in range(torch.cuda.device_count()):
            entry = {"device": f"cuda:{i}", "name": None, "vram_gb": None, "capability": None}
            try:
                entry["name"] = torch.cuda.get_device_name(i)
            except Exception:
                pass
            try:
                props = torch.cuda.get_device_properties(i)
                entry["vram_gb"] = _bytes_gb(props.total_memory)
                entry["capability"] = f"sm_{props.major}{props.minor}"
            except Exception:
                pass
            out.append(entry)
    except Exception:
        pass
    return out


def _mps():
    """Apple-silicon GPU, which reports through MPS rather than CUDA."""
    try:
        import torch
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return True
    except Exception:
        pass
    return False


def _disk():
    """Free space where FunUI lives -- the volume that fills up with renders."""
    try:
        usage = shutil.disk_usage(str(config.ROOT))
        return {"total_gb": _bytes_gb(usage.total), "free_gb": _bytes_gb(usage.free)}
    except Exception:
        return {"total_gb": None, "free_gb": None}


def _os_name():
    try:
        if sys.platform == "darwin":
            return f"macOS {platform.mac_ver()[0]}".strip()
        if sys.platform.startswith("win"):
            return f"Windows {platform.release()}"
        # Prefer the distro's own pretty name over the kernel version.
        osr_path = "/etc/os-release"
        if os.path.exists(osr_path):
            with open(osr_path, errors="replace") as f:
                for line in f:
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip().strip('"')
        return f"{platform.system()} {platform.release()}"
    except Exception:
        return None


def _torch():
    info = {"version": None, "cuda": None, "attention": None}
    try:
        import torch
        info["version"] = torch.__version__
        info["cuda"] = getattr(torch.version, "cuda", None)
    except Exception:
        pass
    # Which fast-attention backend is actually importable. This is the line that
    # answers "is sage actually installed on this rental?" without digging
    # through the launch args.
    for mod, label in (("sageattention", "SageAttention"), ("flash_attn", "FlashAttention"),
                       ("xformers", "xformers")):
        try:
            m = __import__(mod)
            info["attention"] = f"{label} {getattr(m, '__version__', '')}".strip()
            break
        except Exception:
            continue
    return info


def _comfy_version():
    try:
        import comfyui_version
        return comfyui_version.__version__
    except Exception:
        return None


def collect():
    """The whole About payload. Static enough that the frontend caches it per load."""
    gpus = _gpus()
    return {
        "host": platform.node() or None,
        "os": _os_name(),
        "cpu": _cpu(),
        "memory": _memory(),
        "gpus": gpus,
        "mps": _mps() if not gpus else False,
        "disk": _disk(),
        "python": platform.python_version(),
        "torch": _torch(),
        "comfyui": _comfy_version(),
    }


def memory_line() -> str:
    """Where memory stands right now, for the Log: this process, the machine's RAM and the card. Never raises.

    Said before work that can kill the process (a sampler start, a LoRA applied): a run the box ends for memory leaves
    no error to read, only the last thing it said."""
    parts = []
    try:
        import psutil
        vm = psutil.virtual_memory()
        parts.append(f"RAM {(vm.total - vm.available) / 2 ** 30:.1f} of {vm.total / 2 ** 30:.1f} GiB used, "
                     f"this process {psutil.Process().memory_info().rss / 2 ** 30:.1f} GiB")
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            parts.append(f"GPU {(total - free) / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB used")
    except Exception:  # noqa: BLE001
        pass
    return "; ".join(parts) or "memory not readable here"


# --- live numbers, polled by the app's menubar while it is open ---------------------------------------------------------------

_CGROUP = (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
           ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"))
_cpu_seen: dict = {}


def _ram_now() -> dict:
    """RAM against the limit this process really lives under: a container's own limit when it has one, else the machine's."""
    for limit_file, used_file in _CGROUP:
        try:
            with open(limit_file) as lf, open(used_file) as uf:
                raw = lf.read().strip()
                used = int(uf.read().strip())
            if raw.isdigit() and int(raw) < 1 << 50:
                return {"used_gb": _bytes_gb(used), "total_gb": _bytes_gb(int(raw)), "of": "container"}
        except (OSError, ValueError):
            continue
    mem = _memory()
    if mem and "total_gb" in mem and "available_gb" in mem:
        return {"used_gb": round(mem["total_gb"] - mem["available_gb"], 1), "total_gb": mem["total_gb"], "of": "machine"}
    return {}


def _gpu_now() -> dict:
    """The card's load and memory: from NVML when it is there, else nvidia-smi. {} without a card."""
    out = {}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out = {"vram_used_gb": _bytes_gb(total - free), "vram_total_gb": _bytes_gb(total)}
    except Exception:  # noqa: BLE001
        pass
    try:
        import subprocess
        got = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0].split(",")
        out["util"] = int(got[0])
        if "vram_total_gb" not in out:
            out.update(vram_used_gb=round(int(got[1]) / 1024, 1), vram_total_gb=round(int(got[2]) / 1024, 1))
    except Exception:  # noqa: BLE001
        pass
    return out


def live() -> dict:
    """{"cpu": percent, "ram": {used_gb, total_gb, of}, "gpu": {util, vram_used_gb, vram_total_gb}}: what the machine is doing right now. Never raises."""
    out = {}
    try:
        import psutil
        out["cpu"] = round(psutil.cpu_percent(interval=None), 0)
    except Exception:  # noqa: BLE001
        pass
    out["ram"] = _ram_now()
    out["gpu"] = _gpu_now()
    return out
