"""Install one optional attention provider in the backend's Python environment."""

import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from core import update

from . import attention

PACKAGES = {
    "sage": ("SageAttention", "sageattention", "2.2.0"),
    "flash": ("FlashAttention", "flash-attn", "2.8.3.post2"),
}
TITLES = {"attention_" + name: info[0] for name, info in PACKAGES.items()}


def offered(device):
    return bool(torch.version.cuda and attention.supports_optional(device))


def _flash_wheel(version):
    """FlashAttention publishes Torch/CUDA-specific wheels outside the pip index."""
    if sys.platform != "linux" or sys.implementation.name != "cpython":
        return None
    import platform

    cuda = torch.version.cuda.split(".")[0]
    torch_version = ".".join(torch.__version__.split(".")[:2])
    abi = str(torch.compiled_with_cxx11_abi()).upper()
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheel = f"flash_attn-{version}+cu{cuda}torch{torch_version}cxx11abi{abi}-{py}-{py}-linux_{platform.machine()}.whl"
    url = f"https://github.com/Dao-AILab/flash-attention/releases/download/v{version}/{wheel}"
    try:
        with urlopen(Request(url, method="HEAD"), timeout=20):
            return url
    except HTTPError as exc:
        if exc.code != 404:
            raise
    return None


def install(name, allow_source, on_line):
    """Return 'source_required' only after a successful search found no matching wheel."""
    _, package, version = PACKAGES[name]
    requirement = f"{package}=={version}"
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-input"]

    def run(*args, timeout=900):
        proc = update._pip_run([*pip, *args], timeout, on_line)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")

    def checked(*args, timeout=900):
        code, detail = run(*args, timeout=timeout)
        if code:
            raise RuntimeError(detail.strip()[-800:] or "pip could not finish.")

    before = update._pip_freeze()
    if not before:
        raise RuntimeError("Could not read the backend's installed packages.")

    def install_with(constraints):
        binary = ("install", "--progress-bar", "raw", "--only-binary=:all:", "-c", constraints)
        with TemporaryDirectory(prefix="funui-attention-") as temp:
            code, detail = run("download", "--progress-bar", "raw", "--only-binary=:all:", "--no-deps", "--dest", temp, requirement)
            if not code:
                wheel, = Path(temp).glob("*.whl")
                checked(*binary, str(wheel))
                return "installed"
            missing = "No matching distribution found for" in detail and "(from versions: none)" in detail
            if not missing or re.search(r"Retrying|Could not fetch URL|WARNING:|HTTP error", detail, re.I):
                raise RuntimeError(detail.strip()[-800:] or "Could not check for a compatible wheel.")
        url = _flash_wheel(version) if name == "flash" else None
        if url:
            checked(*binary, url)
            return "installed"
        if not allow_source:
            return "source_required"

        checked(*binary, "setuptools", "wheel", "packaging", "ninja", "psutil")
        checked(*binary, f"--no-binary={package}", "--no-build-isolation", requirement, timeout=3600)
        return "installed"

    result = update._constrained(before, install_with)
    if result == "installed":
        module, symbol = attention.IMPORTS[name]
        checked_import = update._pip_run(
            [sys.executable, "-c", f"from {module} import {symbol}"], 60, on_line
        )
        if checked_import.returncode:
            raise RuntimeError("The package was installed, but its attention kernel could not load. See the backend log.")
    return result
