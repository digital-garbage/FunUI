"""Where the backend keeps its own data, and where it looks for model files: one place for modules that need either."""

import os
from pathlib import Path

_find = None


def path() -> Path:
    """The backend's data folder (`FUNUI_DATA`, set at start), made if missing."""
    p = Path(os.environ.get("FUNUI_DATA") or Path.home() / ".funui")
    p.mkdir(parents=True, exist_ok=True)
    return p


def models() -> str:
    """The models folder of this install (`FUNUI_MODELS`, set at start)."""
    return os.environ.get("FUNUI_MODELS") or str(path() / "models")


def set_finder(fn) -> None:
    """The backend's model library says how to find a file by name."""
    global _find
    _find = fn


def find_model(name: str):
    """The full path of a model file by its name in the library, or None."""
    return _find(name) if _find else None


_encoders = None


def set_encoder_lister(fn) -> None:
    global _encoders
    _encoders = fn


def encoder_files() -> list:
    """The names of the text encoder files the backend's library has."""
    return _encoders() if _encoders else []
