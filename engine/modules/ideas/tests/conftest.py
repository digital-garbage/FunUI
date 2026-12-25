import pytest


@pytest.fixture(autouse=True)
def isolated_shortcuts(tmp_path, monkeypatch):
    from core import config
    monkeypatch.setattr(config, "SHORTCUTS_FILE", tmp_path / "shortcuts.json")
