"""What the person made is copied aside before anything writes over a file that cannot be read."""

import pytest

from core import config, log, shortcuts, story


@pytest.mark.parametrize("name, read, damaged", [
    ("SHORTCUTS_FILE", shortcuts.listing, '[{"name": "a"},]'),
    ("SHORTCUT_CATEGORIES_FILE", shortcuts._saved_categories, '["a",]'),
    ("REVOLVER_FILE", shortcuts.load_revolver, '{"enabled": true,}'),
    ("MARKERS_FILE", story.markers, '["scene", "next shot",]'),
    ("MARKERS_FILE", story.markers, '{"scene": 1}'),
])
def test_every_library_file_that_cannot_be_read_is_copied_and_said_once(name, read, damaged, tmp_path, monkeypatch):
    said, path = [], tmp_path / "file.json"
    monkeypatch.setattr(config, name, path)
    monkeypatch.setattr(log, "alert", lambda source, text: said.append(text))
    read()
    assert not said, "a file that is not there yet is no damage"
    path.write_text(damaged, encoding="utf-8")
    read(), read()
    assert (tmp_path / "file.json.bad").read_text(encoding="utf-8") == damaged
    assert len(said) == 1 and "file.json.bad" in said[0]
