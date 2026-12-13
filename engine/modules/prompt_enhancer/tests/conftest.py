import pytest


@pytest.fixture(autouse=True)
def _history_in_a_temp_folder(tmp_path, monkeypatch):
    """No test writes the chat history file of the real pack."""
    from engine.modules.prompt_enhancer import history
    monkeypatch.setattr(history, "FILE", tmp_path / "enhancer_history.json")


@pytest.fixture
def comfyui():
    """v5 tests asked for a ComfyUI to import; the backend needs none."""
    return None


@pytest.fixture(autouse=True)
def _installs_allowed(request):
    """Tests run as if the person had said yes to installs; the ones about asking clear it themselves."""
    from engine.modules.prompt_enhancer import gguf
    gguf.ALLOWED.set()
    yield
    gguf.ALLOWED.clear()
