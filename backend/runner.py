"""From a frozen job to its results: pick the model family, give it a job context, turn failures into reasons.

The model module owns its baseline run; this file only hands it the server's
services (memory, model files, the asset store, progress, cancel) and keeps the
promises every job gets: out of memory, NaN or a missing file is a job error with
a plain sentence, never a crash of the server.
"""

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch

from shared.contract import read_model, validate_model

from .jobs import Cancelled, Job, JobFailed, RunControl
from .memory import Memory, OutOfMemory

MODEL_PACKAGE = "v6modules.models"


def model_families() -> Dict[str, Any]:
    """family -> (declaration, package name) for every model module whose declaration is valid."""
    pkg = importlib.import_module(MODEL_PACKAGE)
    out = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        name = f"{MODEL_PACKAGE}.{info.name}"
        try:
            decl = validate_model(read_model(importlib.import_module(name)), source=name)
        except Exception:
            continue                      # a broken model module is simply absent
        out[decl.family] = (decl, name)
    return out


@dataclass
class JobContext:
    job_id: str
    memory: Memory
    device: torch.device
    dtype: torch.dtype
    control: RunControl
    library: Any
    assets: Any
    cache: Dict[Any, Any] = field(default_factory=dict)

    def model_file(self, sha: str):
        try:
            return self.library.find(sha)
        except FileNotFoundError as exc:
            raise JobFailed(str(exc), stage="load") from None

    def check_cancel(self) -> None:
        self.control.check_cancel()

    def progress(self, done: int, total: int, stage: str = "sample") -> None:
        self.control.progress(done, total, stage)

    def save(self, data: bytes, kind: str) -> str:
        return self.assets.put(data, kind)


PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class Runner:
    def __init__(self, library, assets, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.memory = Memory(device=str(self.device))
        self.library, self.assets = library, assets
        self.families = model_families()
        self.cache: Dict[Any, Any] = {}

    def dtype(self, manifest) -> torch.dtype:
        if self.device.type == "cpu":
            return torch.float32           # the CPU path stays in float32 (half precision there is slow and lossy)
        return PRECISIONS.get((manifest.get("providers") or {}).get("precision", "bf16"), torch.bfloat16)

    def missing_assets(self, manifest) -> List[str]:
        out = []
        for items in (manifest.get("inputs", {}).get("media") or {}).values():
            for item in items:
                if not self.assets.has(item["sha256"]):
                    out.append(item["sha256"])
        return out

    def __call__(self, job: Job, control: RunControl) -> Dict[str, List[str]]:
        manifest = job.manifest
        family = manifest["model"]["family"]
        if family not in self.families:
            raise JobFailed(f"This server cannot run the model family {family!r}.", stage="load")
        for step in manifest.get("plan") or []:
            raise JobFailed(f"The module {step['module']} is not on this server.", stage=step["station"], module=step["module"])
        missing = self.missing_assets(manifest)
        if missing:
            raise JobFailed(f"{len(missing)} input file(s) never reached the server.", stage="prepare")
        _decl, package = self.families[family]
        model_server = importlib.import_module(f"{package}.server")
        ctx = JobContext(job.id, self.memory, self.device, self.dtype(manifest), control, self.library, self.assets, self.cache)
        self.memory.new_job()
        try:
            with torch.inference_mode():
                results = model_server.run(manifest, ctx)
        except (JobFailed, Cancelled):
            raise
        except OutOfMemory as exc:
            raise JobFailed(str(exc), stage="load") from None
        except torch.OutOfMemoryError:
            self.memory.release_all()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise JobFailed(f"The {self.device} ran out of memory during the run. Try a smaller size or fewer frames.",
                            stage="sample") from None
        except FloatingPointError as exc:
            raise JobFailed(str(exc), stage="sample") from None
        except ValueError as exc:
            raise JobFailed(str(exc), stage="prepare") from None
        finally:
            job.memory = self.memory.report.to_dict()
        return results
