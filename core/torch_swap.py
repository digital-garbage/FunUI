"""Switch this server's torch to a newer CUDA build of the SAME versions -- or leave it as it was.

The build is chosen, not fixed: the newest CUDA the card's driver can run, among the builds the PyTorch index has for the torch version
that is installed (`plan`). Packages that were built for the old CUDA or torch are named before anything is downloaded.

Why: on a Blackwell rental, torch 2.10+cu128 sampled int8 models ~2x slower than bf16; the
same torch from the cu130 index made int8 faster than bf16 (2026-10-10).

Order is the safety. Everything is DOWNLOADED first (a failed download changes nothing), then
installed from those files only, then a fresh interpreter must import all three and report
CUDA 13. If any of that fails the old build is put back. A torch that does not import means a
ComfyUI that does not start, and then there is no UI left to repair it from.

Pins carry the local tag (`torch==2.10.0+cu130`): a bare `torch==2.10.0` is already satisfied
by `2.10.0+cu128`, so pip does nothing -- which is exactly how the hand-typed version failed.
"""

import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import urllib.request
from importlib import metadata

PACKAGES = ("torch", "torchvision", "torchaudio")
INDEX = "https://download.pytorch.org/whl/{tag}"
PYPI = "https://pypi.org/simple"
TARGET = "cu130"
NEED_FREE = 12 * 1024 ** 3       # the cu13 runtime wheels alone are several GB
# Compiled against one torch: worth checking after the swap, not touched by it.
COMPILED = ("xformers", "sageattn3", "flash_attn", "flash-attn")

step = None          # what is happening now, for the UI's progress card


def tag_cuda(tag):
    """`cu130` -> (13, 0), `cu126` -> (12, 6); None for anything else."""
    m = re.fullmatch(r"cu(\d\d)(\d)", tag or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def driver_cuda(run=subprocess.run):
    """The newest CUDA the installed driver can run, from nvidia-smi: (13, 0), or None when it cannot be read."""
    try:
        out = run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _fetch(url, timeout=20):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def index_tags(fetch=_fetch):
    """The CUDA builds the PyTorch index lists (`cu126`, `cu128`, `cu130` ...), newest first."""
    html = fetch(INDEX.format(tag="").rstrip("/") + "/")
    return sorted({t for t in re.findall(r'cu\d{3}', html) if tag_cuda(t)}, key=tag_cuda, reverse=True)


def has_build(version, tag, fetch=_fetch):
    """Whether the index has this torch version (`2.10.0`) built for `tag`, for this Python."""
    html = fetch(INDEX.format(tag=tag) + "/torch/")
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return bool(re.search(rf"torch-{re.escape(version)}(\+|%2B){tag}-{py}-", html))


def at_risk(installed=None):
    """Installed packages that a change of CUDA or torch build can break: ones compiled against torch, and ones built for one CUDA major."""
    names = [d.metadata["Name"] for d in (installed if installed is not None else metadata.distributions()) if d.metadata["Name"]]
    low = {n.lower().replace("_", "-"): n for n in names}
    compiled = [n for key, n in low.items() if key in {c.replace("_", "-") for c in COMPILED}]
    by_major = [n for key, n in low.items() if re.search(r"(cu1\d\d?x?|cuda-?1\dx?)$", key) and not key.startswith(("nvidia-", "torch"))]
    return sorted(set(compiled + by_major))


def plan(fetch=_fetch, driver=driver_cuda):
    """What a switch would do, decided before any download: {"current", "driver", "tag", "version", "at_risk", "why"}. `tag` is None when
    there is nothing better to switch to (`why` says why)."""
    torch_v = _version("torch")
    if not torch_v:
        return {"tag": None, "why": "torch is not installed in this Python."}
    import torch
    version, old = torch_v.split("+")[0], (torch_v.split("+")[1] if "+" in torch_v else None)
    if not getattr(torch.version, "cuda", None):
        return {"tag": None, "current": old, "why": "This torch has no CUDA (a Mac, or a CPU build)."}
    have = tag_cuda(old)
    if old and not have:
        return {"tag": None, "current": old, "why": f"torch {torch_v} is not a CUDA build ({old}); there is nothing to compare it with."}
    want = driver()
    try:
        tags = index_tags(fetch)
    except (OSError, ValueError) as exc:
        return {"tag": None, "current": old, "driver": want, "why": f"The PyTorch download site could not be reached: {exc}"}
    floor = (12, 8) if _capability_major() >= 10 else (0, 0)          # Blackwell cards need a build for sm_100 and up
    for tag in tags:
        got = tag_cuda(tag)
        if have and got <= have:
            break
        if want and got > want or got < floor:
            continue
        try:
            if not has_build(version, tag, fetch):
                continue
        except (OSError, ValueError):
            continue
        return {"tag": tag, "current": old, "driver": want, "version": version, "at_risk": at_risk(),
                "why": f"CUDA {got[0]}.{got[1]}: the newest build of torch {version} that this driver ({want[0]}.{want[1]}) can run." if want
                else f"CUDA {got[0]}.{got[1]}: the newest build of torch {version} (the driver's CUDA version could not be read)."}
    return {"tag": None, "current": old, "driver": want, "why": f"torch {torch_v} is already the newest CUDA build of its version that this driver can run."}


def _capability_major():
    try:
        import torch
        return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    except (RuntimeError, AssertionError):
        return 0


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _pip(args, timeout):
    return subprocess.run([sys.executable, "-m", "pip", *args, "--disable-pip-version-check"],
                          capture_output=True, text=True, timeout=timeout)


def _tail(proc):
    return "\n".join(((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()[-6:])


def _pins(have, tag):
    """`torch==2.10.0+cu130` for each installed package; no tag means PyPI's own build."""
    return [f"{p}=={v.split('+')[0]}{'+' + tag if tag else ''}" for p, v in have.items()]


def _constraints(path):
    """Everything else stays at the version it is now. torch's own family and the CUDA runtime
    wheels are left free: they are what changes."""
    proc = _pip(["freeze", "--exclude-editable"], 120)
    free = PACKAGES + ("triton", "nvidia-", "cuda-", "cuda_")   # cuda-bindings & co are CUDA-major specific
    def freed(name):
        name = name.lower()
        return name in PACKAGES or name.startswith(tuple(f for f in free if f not in PACKAGES))        # torchsde and the like are not torch itself
    lines = [l for l in proc.stdout.splitlines() if "==" in l and not freed(l.split("==")[0])]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _release(path, output):
    """Unpin the constrained packages pip names in its conflict report, so the solver can move
    them to what the new torch needs. -> whether anything was freed (else a retry is pointless)."""
    import re
    text = " ".join(l for l in output.lower().replace("_", "-").splitlines() if not l.lstrip().startswith("[notice]"))
    with open(path) as f:
        lines = f.read().splitlines()
    def named(l):
        return re.search(r"(?<![a-z0-9.-])" + re.escape(l.split("==")[0].lower().replace("_", "-")) + r"(?![a-z0-9-])", text) is not None
    kept = [l for l in lines if not named(l)]
    with open(path, "w") as f:
        f.write("\n".join(kept) + "\n")
    return len(kept) < len(lines)


def _imports(names):
    """CUDA version a FRESH interpreter's torch reports, or the error. This process keeps the old
    torch in memory until the restart, so asking here would always say the old answer."""
    proc = subprocess.run([sys.executable, "-c", f"import {', '.join(names)}; print(torch.version.cuda)"],
                          capture_output=True, text=True, timeout=300)
    return (proc.stdout.strip().splitlines() or [""])[-1] if proc.returncode == 0 else None, _tail(proc)


def swap(timeout=3600, tag=None):
    """-> {"installed": bool (the new build is on disk), "message": str, "rebuild": [names]}. `tag` is the build to take (default: `plan`'s)."""
    global step
    have = {p: _version(p) for p in PACKAGES if _version(p)}
    if "torch" not in have:
        return {"installed": False, "message": "torch is not installed in this Python, so there is nothing to switch."}
    import torch
    if not getattr(torch.version, "cuda", None):
        return {"installed": False, "message": "This torch has no CUDA (a Mac, or a CPU build): there is no CUDA 13 build to switch to."}
    torch_v = have["torch"]
    old_tag = torch_v.split("+")[1] if "+" in torch_v else None
    if tag is None:
        chosen = plan()
        if not chosen.get("tag"):
            return {"installed": False, "message": chosen.get("why") or "There is no better build to switch to."}
        tag = chosen["tag"]
    if old_tag == tag:
        return {"installed": False, "message": f"torch {torch_v} is already the {tag} build."}
    if old_tag and not old_tag.startswith("cu"):
        return {"installed": False, "message": f"torch {torch_v} is not a CUDA build ({old_tag}); switching it is not something this can judge."}
    target_major = (tag_cuda(tag) or (13, 0))[0]
    work = tempfile.mkdtemp(prefix="funui_torch_")
    try:
        if min(shutil.disk_usage(place).free for place in (work, sysconfig.get_path("purelib"))) < NEED_FREE:          # the download lies in one place, the packages in another
            return {"installed": False, "message": f"Not enough free disk for the download and the packages (each needs ~{NEED_FREE // 1024 ** 3} GB). Nothing was changed."}
        constraints = f"{work}/constraints.txt"
        _constraints(constraints)
        new = _pins(have, tag)
        step = f"Downloading {', '.join(new)} (several GB)…"
        for _ in range(4):
            proc = _pip(["download", "-d", f"{work}/wheels", "--index-url", INDEX.format(tag=tag),
                         "--extra-index-url", PYPI, "-c", constraints, *new], timeout)
            if proc.returncode == 0 or not _release(constraints, (proc.stderr or "") + (proc.stdout or "")):
                break
        if proc.returncode != 0:
            return {"installed": False, "message": f"The download failed, so nothing was changed.\n{_tail(proc)}"}
        step = "Installing the downloaded build…"
        proc = _pip(["install", "--no-index", "--find-links", f"{work}/wheels", "-c", constraints, *new], timeout)
        cuda, err = _imports(list(have)) if proc.returncode == 0 else (None, _tail(proc))
        if cuda and cuda.split(".")[0] == str(target_major):
            rebuild = [n for n in COMPILED if _version(n)]
            return {"installed": True, "rebuild": rebuild,
                    "message": f"torch {', '.join(new)} installed and imports with CUDA {cuda}."
                               + (f" Check these after the restart (built for the old torch): {', '.join(rebuild)}." if rebuild else "")}
        step = "That did not work; putting the old build back…"
        back = _pins(have, old_tag) if old_tag else [f"{p}=={v}" for p, v in have.items()]
        index = ["--index-url", INDEX.format(tag=old_tag), "--extra-index-url", PYPI] if old_tag else []
        undo = _pip(["install", *index, "-c", constraints, *back], timeout)
        restored, _ = _imports(list(have))
        if undo.returncode == 0 and restored:
            return {"installed": False, "message": f"The new build failed to install or import, so the old one ({torch_v}) is back.\n{err}"}
        return {"installed": False, "broken": True,
                "message": (f"The new build failed AND putting {torch_v} back failed. The backend will probably not start "
                            f"after a restart. Fix it in a terminal:\n  {sys.executable} -m pip install --force-reinstall "
                            f"{' '.join(back)} {' '.join(index)}\n{err}\n{_tail(undo)}")}
    except subprocess.TimeoutExpired:
        return {"installed": False, "message": "pip took too long and was stopped. Check the terminal: torch may be half-installed."}
    finally:
        step = None
        shutil.rmtree(work, ignore_errors=True)
