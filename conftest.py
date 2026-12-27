"""Shared test setup for the whole tree."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _own_addons_file(tmp_path, monkeypatch):
    """A developer's own addons.json must not decide what a test sees."""
    from core import config
    monkeypatch.setattr(config, "ADDONS_FILE", tmp_path / "addons.json")


@pytest.fixture(autouse=True)
def _quarantine_in_tmp(tmp_path, monkeypatch):
    """A test that makes a module fail must never write the real quarantine file."""
    from core import config
    monkeypatch.setattr(config, "QUARANTINE_FILE", tmp_path / "quarantine.json")


@pytest.fixture(autouse=True)
def _own_jobs():
    """A render or export one test leaves unfinished must not make the app look busy to the next."""
    from core import jobs
    yield
    for kept in (jobs._jobs, jobs._waiting, jobs._stop, jobs._can_stop):
        kept.clear()


@pytest.fixture(autouse=True)
def _own_kernels():
    """A fast kernel one test turns off must not be named as off in the notes of the next one's runs."""
    yield
    quant = sys.modules.get("backend.quant")
    if quant is not None:
        quant._BROKEN.clear()
        quant._TURNED_OFF.clear()
