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


def test_the_length_and_aspect_macros_come_from_the_run():
    from engine.modules.prompt_enhancer import server
    assert server.length_text({"seconds": 5.04, "frames": 121, "fps": 24}) == "5.0 seconds (121 frames at 24 fps)"
    assert server.length_text({"width": 64}) == ""
    assert server.aspect_text({"width": 1024, "height": 576}) == "16:9 landscape"
    assert server.aspect_text({"width": 768, "height": 1024}) == "3:4 portrait"
    assert server.aspect_text({"width": 512, "height": 512}) == "1:1 square"
