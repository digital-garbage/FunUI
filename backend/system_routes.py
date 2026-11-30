"""Small calls of the settings screens that belong to the server itself: the torch build chip and the Veda predictor files."""

import logging
import threading
from pathlib import Path

from aiohttp import web

from core import fetch

from . import datadir

log = logging.getLogger(__name__)
MOUNT = "loader_diffusion_model"
HOST = "https://huggingface.co"
LICENSE = {"name": "MiniMax H3 Community License",
           "url": f"{HOST}/Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview/blob/main/LICENSE"}
# FunUI never hosts or mirrors these: a fetch straight from the official repository, started by a click. Sizes and checksums are the
# repositories' own listing (the Git LFS record of each file).
MODELS = (
    {"id": "t2va", "title": "T2VA / FL2VA", "hint": "Text, or first and last frames, to audio and video.",
     "repo": "Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview", "file": "minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors",
     "size": 275415648, "sha256": "2a8d8845c5342756a2781e8e69563940e4bb573c9a40ebb534915ff8fd76573a"},
    {"id": "r2va", "title": "R2VA", "hint": "Reference images or videos to audio and video.",
     "repo": "Veda-Sparse/Minimax-H3-R2VA-Veda-Preview", "file": "minimax_h3_r2va_veda_preview_fp8.safetensors",
     "size": 275415752, "sha256": "23edace948693772be33d5cc945d302d2b037a29bd44bd57071bfbdd8b02517d"},
)
_state, _lock = {}, threading.Lock()


def slow_int8_build():
    """Why int8 models sample slowly on this torch build, or None. Measured on a Blackwell card: torch built for CUDA 12 samples an
    int8 model about 2x slower than bf16; the CUDA 13 build makes it faster."""
    import torch
    cuda = getattr(torch.version, "cuda", None)
    try:
        if not cuda or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            return None
        if int(cuda.split(".")[0]) >= 13:
            return None
    except (RuntimeError, ValueError):
        return None
    return (f"torch is built for CUDA {cuda}: on this Blackwell GPU int8 models sample about 2x slower than on a CUDA 13 build. "
            "Stop the backend and reinstall torch, torchvision and torchaudio (same versions) with --force-reinstall "
            "--index-url https://download.pytorch.org/whl/cu130")


def folder() -> Path:
    return Path(datadir.models()) / "veda"


def files() -> list:
    """The predictor files in models/veda, by name. A `.part` is not one."""
    return sorted(p.name for p in folder().glob("*.safetensors")) if folder().is_dir() else []


def listing() -> dict:
    present = files()
    rows = []
    for m in MODELS:
        s = _state.get(m["id"]) or {}
        row = {k: m[k] for k in ("id", "title", "hint", "file", "size")}
        row["url"] = f"{HOST}/{m['repo']}/resolve/main/{m['file']}"
        row["state"] = "downloading" if s.get("state") == "downloading" else "ready" if m["file"] in present else "error" if s.get("state") == "error" else "absent"
        row.update(done=s.get("done", 0), error=s.get("error", ""))
        rows.append(row)
    return {"files": present, "models": rows, "license": LICENSE}


def download(model_id: str, get=None) -> bool:
    """Start the download in a thread. False when the id is unknown, the file is there already, or it is already running."""
    spec = next((m for m in MODELS if m["id"] == model_id), None)
    get = get or fetch.to_file
    with _lock:
        if spec is None or (_state.get(model_id) or {}).get("state") == "downloading" or spec["file"] in files():
            return False
        _state[model_id] = {"state": "downloading", "done": 0, "error": ""}

    def work():
        try:
            target = folder()
            target.mkdir(parents=True, exist_ok=True)
            get(f"{HOST}/{spec['repo']}/resolve/main/{spec['file']}", target / spec["file"],
                lambda done, total: _state[model_id].update(done=done), size=spec["size"], sha256=spec["sha256"])
            _state[model_id] = {"state": "ready", "done": spec["size"], "error": ""}
            log.info("Veda predictor %s downloaded to %s", spec["title"], target / spec["file"])
        except Exception as exc:  # noqa: BLE001 -- shown beside the button, and in the log
            _state[model_id] = {"state": "error", "done": 0, "error": f"{type(exc).__name__}: {exc}"}
            log.warning("Veda predictor %s could not be downloaded: %s", spec["title"], exc)

    threading.Thread(target=work, name=f"funui-veda-{model_id}", daemon=True).start()
    return True


def routes():
    async def torch_build(_req):
        import asyncio
        return web.json_response({"slow_int8": await asyncio.to_thread(slow_int8_build)})      # imports torch and asks the card: not on the event loop

    async def veda(_req):
        return web.json_response(listing())

    async def veda_download(req):
        try:
            body = await req.json()
        except ValueError:
            body = None
        return web.json_response({"started": download(str(body.get("id") or "") if isinstance(body, dict) else "")})

    base = f"/api/m/{MOUNT}"
    return [("GET", base + "/torch", torch_build), ("GET", base + "/veda", veda), ("POST", base + "/veda/download", veda_download)]
