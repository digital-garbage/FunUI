"""How a module reaches core, in both contexts, decided once.

A module cannot simply `import core`. Inside ComfyUI the pack is imported by file
location, so `core` is only reachable beneath the pack's own package; under the
tests and the dev server the repo root IS on sys.path, so it is top-level. A
static relative import gets one of those right and breaks the other.

Every module therefore imports core THROUGH here -- `from ..._core import traits`
-- and this file holds the only place that has to know about the difference. The
leading underscore keeps it out of the module scan.
"""

import importlib

NAMES = ("addons", "chain", "config", "contract", "control", "dit_hooks", "envelope_http", "fetch", "graph", "input_steer", "jobs", "latent_stats", "log", "media", "patching", "projects", "rated_dial", "registry", "relations", "run", "schema", "shortcuts", "streams", "sysinfo", "temp_files", "traits", "vae_tiles", "video_pipe", "nvidia")


def __getattr__(name):
    """A core module is imported when a module first asks for it, not all at once: the app on its own (no torch) can then use the
    modules that need only a few of them, and a failure names the core module that really failed."""
    if name not in NAMES:
        raise AttributeError(name)
    try:                                         # root on sys.path: tests, dev server
        module = importlib.import_module(f"core.{name}")
    except ModuleNotFoundError as exc:
        if exc.name not in ("core", f"core.{name}"):
            raise                                # a dependency of that core module is missing: say which
        module = importlib.import_module(f"..core.{name}", __package__)          # inside ComfyUI: a subpackage of the pack
    globals()[name] = module
    return module


__all__ = ["addons", "chain", "config", "contract", "control", "dit_hooks", "envelope_http", "fetch", "graph", "input_steer", "jobs", "latent_stats", "log", "media", "patching", "projects", "rated_dial", "registry", "relations", "run", "schema", "shortcuts", "streams", "sysinfo", "temp_files", "traits", "vae_tiles", "video_pipe", "nvidia"]
