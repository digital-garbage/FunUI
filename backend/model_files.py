"""Where the server finds model files: its own folders and any ComfyUI installation beside it.

ComfyUI's folders are only read, never written: FunUI does not move, copy,
rename or delete a file there and does not touch ComfyUI's settings. A file is
used where it lies (soft migration). Files are named by their sha256, which is
computed once and remembered by size and modification time in FunUI's own folder.
"""

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import weights

# ComfyUI folder names and the kind of file FunUI expects in each.
COMFY_FOLDERS = {
    "checkpoints": "checkpoint", "diffusion_models": "denoiser", "unet": "denoiser",
    "text_encoders": "text_encoder", "clip": "text_encoder", "vae": "vae", "loras": "lora",
    "upscale_models": "upscaler", "latent_upscale_models": "upscaler",
}
SUFFIXES = (".safetensors", ".sft")
GUESSES = ("~/ComfyUI", "~/comfy/ComfyUI", "~/Documents/ComfyUI", "/workspace/ComfyUI", "/opt/ComfyUI", "/ComfyUI")


@dataclass
class ModelFile:
    path: Path
    kind: str            # checkpoint, denoiser, text_encoder, vae, lora, upscaler
    source: str          # "funui" or "comfyui: <install>"
    size: int
    sha256: Optional[str] = None

    def to_public(self) -> dict:
        return {"name": self.path.name, "kind": self.kind, "source": self.source, "size": self.size,
                "sha256": self.sha256}


def comfy_installs(explicit: Iterable[str] = (), guess: bool = True) -> List[Path]:
    """ComfyUI folders: those named, then the usual places. A folder counts when it has `models/` and `comfy/`."""
    found, seen = [], set()
    for raw in list(explicit) + (list(GUESSES) if guess else []):
        p = Path(os.path.expanduser(raw))
        try:
            real = p.resolve()
        except OSError:
            continue
        if real in seen or not (real / "models").is_dir() or not (real / "comfy").is_dir():
            continue
        seen.add(real)
        found.append(real)
    return found


def extra_paths(install: Path) -> List[Tuple[Path, str]]:
    """(folder, kind) pairs from ComfyUI's extra_model_paths.yaml, read-only. A broken file is skipped."""
    out = []
    path = install / "extra_model_paths.yaml"
    if not path.is_file():
        return out
    try:
        import yaml
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return out
    if not isinstance(config, dict):
        return out
    for section in config.values():
        if not isinstance(section, dict):
            continue
        base = section.get("base_path")
        base = Path(os.path.expanduser(str(base))) if base else install
        if not base.is_absolute():
            base = install / base
        for name, value in section.items():
            kind = COMFY_FOLDERS.get(name)
            if kind is None or not isinstance(value, str):
                continue
            for line in value.splitlines():
                line = line.strip()
                if line:
                    folder = Path(os.path.expanduser(line))
                    out.append((folder if folder.is_absolute() else base / folder, kind))
    return out


class Library:
    def __init__(self, own: Path, state: Path, comfy: Iterable[str] = (), guess_comfy: bool = True):
        self.own = Path(own)
        self.hash_cache = Path(state) / "hashes.json"
        self.hash_cache.parent.mkdir(parents=True, exist_ok=True)
        self.comfy = comfy_installs(comfy, guess_comfy)
        self.files: Dict[Path, ModelFile] = {}
        self._lock = threading.Lock()

    def folders(self) -> List[Tuple[Path, str, str]]:
        out = [(self.own / name, kind, "funui") for name, kind in COMFY_FOLDERS.items()]
        for install in self.comfy:
            label = f"comfyui: {install}"
            out += [(install / "models" / name, kind, label) for name, kind in COMFY_FOLDERS.items()]
            out += [(folder, kind, label) for folder, kind in extra_paths(install)]
        return out

    def scan(self) -> List[ModelFile]:
        """Look again. Cheap: names, sizes and the remembered hashes only."""
        found: Dict[Path, ModelFile] = {}
        for folder, kind, source in self.folders():
            if not folder.is_dir():
                continue
            for root, _dirs, names in os.walk(folder, followlinks=True):
                for name in sorted(names):
                    if not name.lower().endswith(SUFFIXES):
                        continue
                    path = Path(root) / name
                    try:
                        real = path.resolve()
                        size = real.stat().st_size
                    except OSError:
                        continue
                    if real in found:
                        continue
                    old = self.files.get(real)
                    found[real] = ModelFile(real, kind, source, size, old.sha256 if old and old.size == size else None)
        with self._lock:
            self.files = found
        return list(found.values())

    def hash(self, f: ModelFile) -> str:
        if f.sha256 is None:
            f.sha256 = weights.sha256(f.path, self.hash_cache)
        return f.sha256

    def find(self, sha: str) -> Path:
        """The path of the file with this sha256. Hashes unhashed files (remembered) until it is found."""
        for attempt in range(2):
            with self._lock:
                files = list(self.files.values())
            for f in files:
                if f.sha256 == sha:
                    return f.path
            for f in files:
                if f.sha256 is None and self.hash(f) == sha:
                    return f.path
            if attempt == 0:
                self.scan()
        raise FileNotFoundError(f"The server has no model file with hash {sha[:12]}.")

    def hash_all(self, stop: Optional[threading.Event] = None) -> None:
        """Hash every file not hashed yet (run in the background, so listings gain names over time)."""
        with self._lock:
            files = [f for f in self.files.values() if f.sha256 is None]
        for f in files:
            if stop is not None and stop.is_set():
                return
            try:
                self.hash(f)
            except OSError:
                continue

    def listing(self) -> List[dict]:
        with self._lock:
            return [f.to_public() for f in sorted(self.files.values(), key=lambda f: (f.kind, f.path.name.lower()))]
