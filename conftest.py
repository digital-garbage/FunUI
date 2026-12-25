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
