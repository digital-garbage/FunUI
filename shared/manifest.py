"""The job manifest: one frozen request, and its name.

A manifest is everything the server needs to run a job and nothing else. Once
made it never changes: editing the project afterwards makes a new manifest with
a new id, never a change to a job that was already sent. The id is the hash of
the manifest's canonical form, so the same request always has the same name and
two different requests never share one.
"""

import copy
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Dict, List

MANIFEST_VERSION = 1

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """A manifest the server will not run."""


def canonical(manifest: Dict[str, Any]) -> bytes:
    """One spelling of a manifest: sorted keys, no spaces, UTF-8, and no NaN or infinity anywhere."""
    try:
        return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except ValueError as exc:             # a NaN or infinity: json has no spelling for it that both sides agree on
        raise ManifestError(f"a manifest holds only finite numbers ({exc})") from None
    except TypeError as exc:
        raise ManifestError(f"a manifest holds only plain data ({exc})") from None


def job_id(manifest: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical(manifest)).hexdigest()


def _frozen(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _frozen(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value


def freeze(manifest: Dict[str, Any]):
    """(id, read-only copy). The copy is deep, so nothing the caller still holds can change it."""
    own = copy.deepcopy(manifest)
    problems = check(own)
    if problems:
        raise ManifestError("; ".join(problems))
    return job_id(own), _frozen(own)


def thaw(frozen) -> Any:
    """A plain, writable deep copy of a frozen manifest (for sending as JSON)."""
    if isinstance(frozen, MappingProxyType) or isinstance(frozen, dict):
        return {k: thaw(v) for k, v in frozen.items()}
    if isinstance(frozen, tuple):
        return [thaw(v) for v in frozen]
    return frozen


def _hash_ok(value) -> bool:
    return isinstance(value, str) and bool(_SHA256.match(value))


def _finite(value) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return True


def check(manifest: Any) -> List[str]:
    """Every problem with a manifest's shape, or an empty list. The server runs this on every job it is sent."""
    if not isinstance(manifest, dict):
        return ["a manifest is an object"]
    problems: List[str] = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append(f"manifest_version must be {MANIFEST_VERSION}")
    if not isinstance(manifest.get("backend_version"), str) or not manifest["backend_version"]:
        problems.append("backend_version is missing")
    if not _finite(manifest):
        problems.append("a manifest holds only finite numbers")

    model = manifest.get("model")
    if not isinstance(model, dict):
        problems.append("model is missing")
    else:
        if not isinstance(model.get("family"), str) or not model["family"]:
            problems.append("model.family is missing")
        if not isinstance(model.get("mode"), str) or not model["mode"]:
            problems.append("model.mode is missing")
        files = model.get("files")
        if not isinstance(files, dict) or "denoiser" not in files:
            problems.append("model.files must name at least the denoiser")
        else:
            for part, entry in files.items():
                if not isinstance(entry, dict) or not _hash_ok(entry.get("sha256")):
                    problems.append(f"model.files.{part} needs a sha256")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        problems.append("inputs is missing")
    else:
        if not isinstance(inputs.get("prompt"), str):
            problems.append("inputs.prompt must be text (it may be empty only if the model says so)")
        media_all = inputs.get("media") or {}
        if not isinstance(media_all, dict):
            problems.append("inputs.media must map roles to lists of files")
            media_all = {}
        for role, media in media_all.items():
            for i, item in enumerate(media if isinstance(media, list) else [None]):
                if not isinstance(item, dict) or not _hash_ok(item.get("sha256")):
                    problems.append(f"inputs.media.{role}[{i}] needs a sha256")

    size = manifest.get("size")
    if not isinstance(size, dict):
        problems.append("size is missing")
    else:
        for key in ("width", "height", "length"):
            value = size.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                problems.append(f"size.{key} must be a whole number above 0")
            elif value > (100000 if key == "length" else 32768):
                problems.append(f"size.{key} is far beyond anything a model can make")       # a typo or a bad client, not a hardware limit
        fps = size.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps <= 1000:
            problems.append("size.fps must be above 0 and at most 1000")

    seed = manifest.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 63:
        problems.append("seed must be a whole number from 0 to 2^63 - 1")

    plan = manifest.get("plan")
    if not isinstance(plan, list):
        problems.append("plan is missing")
    else:
        for i, step in enumerate(plan):
            if not isinstance(step, dict) or not isinstance(step.get("module"), str) or not isinstance(step.get("station"), str):
                problems.append(f"plan[{i}] needs a module and a station")

    if not isinstance(manifest.get("settings"), dict):
        problems.append("settings is missing")
    if not isinstance(manifest.get("outputs"), list) or not manifest.get("outputs"):
        problems.append("outputs must name what to return")
    return problems
