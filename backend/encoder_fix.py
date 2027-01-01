"""Install what saving a video lacks on this machine, on the person's request: ffmpeg, or NVIDIA's video encoder library.

A rented machine is often a container the host gives CUDA to but not the video encoder, so `libnvidia-encode.so.1` is not there.
The library must be of exactly the driver's version: NVIDIA's own installer for that version is downloaded and only the library is
taken out of it. Nothing else of the driver is installed.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

from . import readiness

SOURCES = ("https://us.download.nvidia.com/XFree86/Linux-x86_64/{v}/NVIDIA-Linux-x86_64-{v}.run",
           "https://us.download.nvidia.com/tesla/{v}/NVIDIA-Linux-x86_64-{v}.run")          # data centre drivers have a folder of their own
_lock = threading.Lock()
_state = {"state": "idle", "say": "", "doing": ""}


def _doing(text: str) -> None:
    """The step that is going on, for the page that watches."""
    with _lock:
        _state["doing"] = text


def can_fix(what: str) -> bool:
    """Whether this machine lets the server install it: Linux, as root (rented containers are), and apt for ffmpeg."""
    if sys.platform != "linux" or os.geteuid() != 0:
        return False
    return bool(shutil.which("apt-get")) if what == "ffmpeg" else bool(shutil.which("nvidia-smi"))


def _run(cmd, timeout=900) -> None:
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
    if done.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {(done.stderr or done.stdout).strip()[-300:]}")


def driver_version() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    version = (out.strip().splitlines() or [""])[0].strip()
    if not re.fullmatch(r"\d+\.\d+(\.\d+)?", version):
        raise RuntimeError(f"the driver's version could not be read from nvidia-smi ({version[:60] or 'no answer'})")
    return version


def _library_folder() -> Path:
    """Where the driver's other libraries are."""
    out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=30).stdout
    for name in ("libcuda.so.1", "libnvidia-ml.so.1"):
        for line in out.splitlines():
            if line.strip().startswith(name) and "x86-64" in line and "=>" in line:
                return Path(line.split("=>", 1)[1].strip()).parent
    return Path("/usr/lib/x86_64-linux-gnu")


def _download(version: str, dest: Path) -> None:
    why = None
    for url in SOURCES:
        try:
            with urllib.request.urlopen(url.format(v=version), timeout=60) as got, open(dest, "wb") as out:
                total, have = int(got.headers.get("Content-Length") or 0), 0
                while block := got.read(1 << 20):
                    out.write(block)
                    have += len(block)
                    _doing(f"Downloading NVIDIA's installer for driver {version}: {have >> 20}" + (f" of {total >> 20} MB ({100 * have // total}%)" if total else " MB"))
            if total and have < total:
                raise OSError(f"the download broke off at {have >> 20} of {total >> 20} MB")
            return
        except OSError as exc:
            why = exc
    raise RuntimeError(f"NVIDIA has no installer to download for driver {version} ({why})")


#: The encoder library and the one it is linked against: a host that withholds the first withholds both.
LIBRARIES = ("libnvcuvid", "libnvidia-encode")


def _load_error() -> str:
    """Why the encoder library does not load in a fresh process, in the loader's own words; "" when it does."""
    done = subprocess.run([sys.executable, "-c", "import ctypes; ctypes.CDLL('libnvidia-encode.so.1')"], capture_output=True, text=True, timeout=60)
    return "" if done.returncode == 0 else (done.stderr.strip().splitlines() or ["it does not say why"])[-1][:300]


def install_encoder_library() -> None:
    version = driver_version()
    folder = _library_folder()
    added: list = []
    with tempfile.TemporaryDirectory() as work:
        package, out = Path(work) / "driver.run", Path(work) / "files"
        _doing(f"Downloading NVIDIA's installer for driver {version}")
        _download(version, package)
        _doing("Taking the video encoder library out of the installer")
        _run(["sh", str(package), "--extract-only", "--target", str(out)])          # it checks its own checksum first
        for name in LIBRARIES:
            source, library, link = out / f"{name}.so.{version}", folder / f"{name}.so.{version}", folder / f"{name}.so.1"
            if link.exists():                                           # the host gave this one: left as it is
                continue
            if not source.is_file():
                raise RuntimeError(f"NVIDIA's installer for driver {version} holds no {name}")
            if not library.exists():
                shutil.copy(source, library)
                added.append(library)
            if os.path.islink(link):                                    # left pointing at a file that is gone
                link.unlink()
            link.symlink_to(library.name)
            added.append(link)
        _run(["ldconfig"], 60)
    _doing("Trying the video encoder")
    why = _load_error()
    if why:
        why = f"the library was installed but does not load here, so it was removed again: {why}"
    else:
        ffmpeg = shutil.which("ffmpeg")
        ok, said = readiness._encode_test(ffmpeg, "h264_nvenc") if ffmpeg else (True, "")
        why = "" if ok else f"the library loads, but the card's encoder still does not start (the host blocks it), so it was removed again. {said}"
    if why:
        for path in added:
            path.unlink(missing_ok=True)
        _run(["ldconfig"], 60)
        raise RuntimeError(why)


def install_ffmpeg() -> None:
    _doing("Reading the package lists")
    _run(["apt-get", "update", "-qq"])
    _doing("Installing ffmpeg")
    _run(["apt-get", "install", "-y", "-qq", "ffmpeg"])


FIXES = {"nvenc": install_encoder_library, "ffmpeg": install_ffmpeg}


def state() -> dict:
    with _lock:
        return dict(_state)


def start(what: str) -> dict:
    """Begin a fix in the background; ask `state` how it went. Raises ValueError for one this machine cannot do."""
    if what not in FIXES or not can_fix(what):
        raise ValueError("This machine does not let FunUI install that.")

    def work():
        try:
            FIXES[what]()
            from engine.models.h3 import server
            server._GPU_ENCODER_REFUSED.clear()                  # the next video tries the card again
            done = {"state": "done", "say": ""}
        except Exception as exc:  # noqa: BLE001 -- whatever went wrong is what the person is told
            done = {"state": "failed", "say": str(exc)[:600]}
        with _lock:
            _state.update(done)

    with _lock:
        if _state["state"] != "running":
            _state.update(state="running", say="", doing="Starting")
            threading.Thread(target=work, daemon=True, name="funui-encoder-fix").start()
        return dict(_state)
