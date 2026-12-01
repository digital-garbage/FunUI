"""A backend that is not this computer reads the shortcuts and lorebook files the client sent with the run."""
import json

from engine.modules.prompt_enhancer import client, enhance


class Run:
    def __init__(self, settings):
        self.settings, self.notes = settings, []

    def note(self, text):
        self.notes.append(text)


def test_the_client_sends_the_picked_shortcuts_and_files(tmp_path, monkeypatch):
    from core import shortcuts
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(name="Fox", triggers=["fox"], replacements=["a red fox with white socks"])])
    book = tmp_path / "book.json"
    book.write_text(json.dumps({"entries": [{"comment": "Mira", "content": "Mira has green eyes.", "keys": ["mira"]}]}))
    run = Run({"shortcuts": "Fox\nNo such", "lorebooks": f"{book}\n{tmp_path / 'gone.json'}"})
    sent, _ = client.prepare(run)
    assert [s["name"] for s in sent["shortcuts"]] == ["Fox"] and list(sent["files"]) == [str(book)]
    assert any("No such" in n for n in run.notes) and any("gone.json" in n for n in run.notes)


def test_the_backend_reads_what_was_sent_not_its_own_library(tmp_path):
    sent = {"shortcuts": [{"name": "Fox", "triggers": ["fox"], "replacements": ["a red fox with white socks"]}],
            "files": {"/mac/book.json": {"entries": [{"comment": "Mira", "content": "Mira has green eyes.", "keys": ["mira"]}]}}}
    groups = enhance.sources(["Fox"], ["/mac/book.json"], library=sent["shortcuts"], loaded=sent["files"])
    text = " ".join(e["block"] for g in groups for e in g)
    assert "a red fox with white socks" in text and "Mira has green eyes." in text


def test_a_run_carries_them_in_its_request(monkeypatch):
    from client import learning
    from core import shortcuts
    monkeypatch.setattr(shortcuts, "listing", lambda: [shortcuts.Shortcut(name="Fox", triggers=["fox"], replacements=["a red fox"])])
    manifest = {"inputs": {"prompt": "a fox"}, "plan": [{"module": "prompt_enhancer"}], "settings": {"prompt_enhancer": {"enabled": True, "shortcuts": "Fox"}}}
    out, _pending, notes = learning.prepare(manifest)
    assert out["learned"]["prompt_enhancer"]["shortcuts"][0]["name"] == "Fox"
    assert any("sent 1 shortcut" in n for n in notes)
