"""How a module reaches core: every module imports core THROUGH here (`from ..._core import media`), so a failing core module is named.
The leading underscore keeps it out of the module scan."""
import importlib

NAMES = ("jobs", "log", "log_policy", "media", "projects", "video_pipe")


def __getattr__(name):
    """A core module is imported when a module first asks for it, not all at once: the app on its own (no torch) can then use the
    modules that need only a few of them, and a failure names the core module that really failed."""
    if name not in NAMES:
        raise AttributeError(name)
    module = importlib.import_module(f"core.{name}")
    globals()[name] = module
    return module


__all__ = list(NAMES)
