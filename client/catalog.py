"""The feature modules this app knows, read from its own copy of the code: no backend is asked what to show.

Each module's declaration (contract 2) sits in `engine/modules/<id>/__init__.py`, torch-free by contract, and is the same file the
backend reads. The backend only says which of them it can run now (a different or older checkout, an add-on it lacks).
"""

import importlib
import logging
import pkgutil
from typing import Dict

from shared.contract import read, validate

log = logging.getLogger(__name__)
_CACHE: Dict[str, dict] = {}


def module_decls() -> Dict[str, dict]:
    """module id -> public declaration, for every valid module declaration in this checkout."""
    if _CACHE:
        return _CACHE
    try:
        pkg = importlib.import_module("engine.modules")
    except ImportError:
        return _CACHE
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        name = f"engine.modules.{info.name}"
        try:
            decl = validate(read(importlib.import_module(name)), source=name)
        except Exception as exc:  # noqa: BLE001 -- a broken declaration is left out and said in the log
            log.warning("module %s left out: %s", name, exc)
            continue
        _CACHE[decl.id] = decl.to_public()
    return _CACHE


_FAMILIES: Dict[str, dict] = {}


def family_decls() -> Dict[str, dict]:
    """family id -> public declaration, for every valid model declaration in this checkout: what the editor knows of the models without asking
    a backend (their stations, defaults and traits). Which files exist is the backend's to say."""
    if _FAMILIES:
        return _FAMILIES
    from shared.contract import read_model, validate_model
    try:
        pkg = importlib.import_module("engine.models")
    except ImportError:
        return _FAMILIES
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        name = f"engine.models.{info.name}"
        try:
            decl = validate_model(read_model(importlib.import_module(name)), source=name)
        except Exception as exc:  # noqa: BLE001 -- a broken declaration is left out and said in the log
            log.warning("model %s left out: %s", name, exc)
            continue
        _FAMILIES[decl.family] = decl.to_public()
    return _FAMILIES
