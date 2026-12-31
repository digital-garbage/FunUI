"""Where the server finds model files: its own folders and any ComfyUI installation beside it.

ComfyUI's folders are only read, never written: FunUI does not move, copy,
rename or delete a file there and does not touch ComfyUI's settings. A file is
used where it lies (soft migration). Files are named by their sha256, which is
computed once and remembered by size and modification time in FunUI's own folder.
"""

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import weights

log = logging.getLogger(__name__)

# the backend folder names and the kind of file FunUI expects in each.
COMFY_FOLDERS = {
    "checkpoints": "checkpoint", "diffusion_models": "denoiser", "unet": "denoiser",
    "text_encoders": "text_encoder", "clip": "text_encoder", "vae": "vae", "loras": "lora",
    "upscale_models": "upscaler", "latent_upscale_models": "upscaler", "h3_correctors": "corrector", "pi_h3": "pi_adapter", "ptd": "ptd_adapter", "veda": "veda_predictor", "spark": "spark_adapter",
}
SUFFIXES = (".safetensors", ".sft", ".gguf")
TORCH_ARCHIVES = (".pt",)        # SparkStreamer's adapter: read only with weights_only, listed for the Streaming module (a LoRA picker never takes it)
SETTLED = 60                 # seconds without a change after which a file counts as downloaded
MAX_FILES = 20000            # a folder list pointing at a whole disk must not make every scan endless
GUESSES = ("~/ComfyUI", "~/comfy/ComfyUI", "~/Documents/ComfyUI", "/workspace/ComfyUI", "/opt/ComfyUI", "/ComfyUI")


@dataclass
class ModelFile:
    path: Path
    kind: str            # checkpoint, denoiser, text_encoder, vae, lora, upscaler
    source: str          # "funui" or "comfyui: <install>"
    size: int
    sha256: Optional[str] = None
    mtime_ns: int = 0
    name: str = ""
    _fits: Optional[list] = None
    _fits_key: Optional[tuple] = None

    def to_public(self) -> dict:
        out = {"name": self.name or self.path.name, "kind": self.kind,
               "source": "comfyui" if self.source.startswith("comfyui") else self.source,
               "size": self.size, "sha256": self.sha256}
        if self.kind in ("checkpoint", "denoiser", "text_encoder", "vae", "corrector"):
            key = (self.size, self.mtime_ns)
            if self._fits_key != key:                 # the header is read once per file version
                from . import identify
                self._fits, self._fits_key = identify.fits(self.path, self.kind), key
            if self._fits is not None:
                out["fits"] = self._fits
        return out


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
        log.warning("%s could not be read, so its model folders are not listed", path)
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


def _unchanged(f: ModelFile) -> bool:
    """The file is still the one that was hashed (same size and modification time)."""
    try:
        st = f.path.stat()
    except OSError:
        return False
    if st.st_size == f.size and st.st_mtime_ns == f.mtime_ns:
        return True
    f.sha256 = None
    return False


def _is_model(path: Path, kind: str) -> bool:
    """Whether a file without an ending holds a model's weights, by its header."""
    from . import gguf_weights
    try:
        weights.header(path)
        return kind == "denoiser" or not gguf_weights.is_gguf(path)
    except weights.WeightsError:
        return False


def _called(f: ModelFile, name: str, folders: int = 6) -> List[str]:
    """The name alone, then with one folder more each time."""
    out, parts = [name], list(f.path.parent.parts)
    while parts and len(out) <= folders:
        out.append(f"{parts.pop().strip('/')}/{out[-1]}")
    return out


class Library:
    def __init__(self, own: Path, state: Path, comfy: Iterable[str] = (), guess_comfy: bool = True, also: Iterable[Path] = ()):
        self.own = Path(own)
        self.also = [Path(a) for a in also if Path(a) != self.own]      # more folders of FunUI's own, e.g. the models folder in the install
        self.hash_cache = Path(state) / "hashes.json"
        self.hash_cache.parent.mkdir(parents=True, exist_ok=True)
        self.comfy = comfy_installs(comfy, guess_comfy)
        self.files: Dict[Path, ModelFile] = {}
        self._told = set()                          # files the Log already named as not offered, by path, size and time
        self._lock = threading.Lock()

    def folders(self) -> List[Tuple[Path, str, str]]:
        out = [(root / name, kind, "funui") for root in (self.own, *self.also) for name, kind in COMFY_FOLDERS.items()]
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
            seen_dirs = set()
            for root, dirs, names in os.walk(folder, followlinks=True):
                try:
                    real_root = os.path.realpath(root)
                except OSError:
                    dirs[:] = []
                    continue
                if real_root in seen_dirs:              # a link loop, or a folder reached twice
                    dirs[:] = []
                    continue
                seen_dirs.add(real_root)
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                if len(found) >= MAX_FILES:
                    break
                for name in sorted(names):
                    low, file_kind = name.lower(), kind
                    if low.endswith(TORCH_ARCHIVES):
                        if kind not in ("lora", "spark_adapter"):
                            continue
                        file_kind = "spark_adapter"       # a .pt in the loras or spark folder is an adapter of that kind, never a LoRA
                    elif "." not in name.split("?")[0]:
                        pass                             # no ending, as wget names a download from Civitai: its content decides, below
                    elif not low.endswith(SUFFIXES) or (low.endswith(".gguf") and kind != "denoiser"):
                        continue                         # a .gguf is read for the denoiser only
                    path = Path(root) / name
                    try:
                        real = path.resolve()
                        st = real.stat()
                    except OSError:
                        continue
                    if real in found:
                        continue
                    old = self.files.get(real)
                    same = old is not None and old.size == st.st_size and old.mtime_ns == st.st_mtime_ns
                    if not same and not low.endswith(SUFFIXES + TORCH_ARCHIVES) and not _is_model(real, kind):
                        continue
                    # shown under the name it has in the folder (a link keeps its own name)
                    found[real] = ModelFile(real, file_kind, source, st.st_size, old.sha256 if same else None,
                                            st.st_mtime_ns, name=path.name)
        with self._lock:
            self.files = found
        return list(found.values())

    def refresh(self, max_age: float = 3.0) -> bool:
        """Look again unless the folders were read a moment ago: a file put in a model folder after the start shows up the next
        time a screen asks, with no rescan to press. True when it looked."""
        now = time.monotonic()
        with self._lock:
            if now - getattr(self, "_scanned", -1e9) < max_age:
                return False
            self._scanned = now
        self.scan()
        return True

    def hash(self, f: ModelFile) -> str:
        if f.sha256 is None:
            st = f.path.stat()
            if st.st_size != f.size or st.st_mtime_ns != f.mtime_ns:
                raise OSError(f"{f.path.name} changed since the folder was read")
            f.sha256 = weights.sha256(f.path, self.hash_cache)
        return f.sha256

    def find(self, sha: str) -> Path:
        """The path of the file with this sha256. Hashes unhashed files (remembered) until it is found."""
        for attempt in range(2):
            with self._lock:
                files = list(self.files.values())
            for f in files:
                if f.sha256 == sha and _unchanged(f):
                    return f.path
            for f in files:
                try:
                    if f.sha256 is None and self.hash(f) == sha:
                        return f.path
                except OSError:
                    continue                        # an unreadable or vanished file is skipped, not fatal
            if attempt == 0:
                self.scan()
        raise FileNotFoundError(f"The server has no model file with hash {sha[:12]}.")

    def hash_all(self, stop: Optional[threading.Event] = None) -> None:
        """Hash every file not hashed yet (run in the background, so listings gain names over time)."""
        with self._lock:
            files = [f for f in self.files.values() if f.sha256 is None]
        big = ("checkpoint", "denoiser", "text_encoder", "vae")
        files.sort(key=lambda f: (f.kind in big, f.size))              # what a picker waits on (adapters, LoRAs, small files) is named before the big checkpoints
        for f in files:
            if stop is not None and stop.is_set():
                return
            try:
                self.hash(f)
            except OSError:
                continue

    def listing(self) -> List[dict]:
        named = self.named()
        self._tell_hidden(named)
        return [shown for _f, shown in named]

    def _tell_hidden(self, named) -> None:
        """Files no picker offers, in the Log once with the reason. One that is still growing is a download: nothing is said yet."""
        from . import identify
        unknown = []
        for f, shown in named:
            what = (f.path, f.size, f.mtime_ns)
            if shown.get("fits") != [] or what in self._told or time.time() - f.mtime_ns / 1e9 < SETTLED:
                continue
            self._told.add(what)
            broken = identify.broken(f.path)
            if broken:
                log.warning("Not offered: %s", broken)
            else:
                unknown.append(f"{f.path.parent.name}/{f.path.name}")
        if unknown:
            more = f" and {len(unknown) - 10} more" if len(unknown) > 10 else ""
            log.info("Not offered, their layers match no model FunUI knows for that folder: %s%s", ", ".join(unknown[:10]), more)

    def named(self) -> List[tuple]:
        """Every file under a name of its own. Different files of the same name all carry their folders, as many as tell them apart, so that a file added
        later never takes over the name another one was picked by; a second copy of the same bytes is left out. `also`: the longer and shorter names a
        file may have been picked by while other files were here."""
        with self._lock:
            files = sorted(self.files.values(), key=lambda f: (f.kind, f.path.name.lower()))
        out, groups = [], {}
        for f in files:
            shown = f.to_public()
            group = groups.setdefault((f.kind, shown["name"]), [])
            twin = next((s for g, s in group if f.sha256 is not None and f.sha256 == g.sha256), None)
            if twin is not None:
                twin["also"] += [n for n in _called(f, twin["name"]) if n not in twin["also"]]
                continue
            shown["also"] = _called(f, shown["name"])
            group.append((f, shown))
            out.append((f, shown))
        for group in groups.values():
            if len(group) < 2:
                continue
            for f, shown in group:
                others = [set(_called(g, s["name"], 99)) for g, s in group if g is not f]
                shown["other"] = next((n for n in _called(f, shown["name"], 99)[1:] if not any(n in o for o in others)), None)
            for f, shown in group:
                shown["name"] = shown.pop("other") or str(f.path)
        return out
