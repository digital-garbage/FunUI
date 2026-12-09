from backend.pipnote import PipNote


def test_pip_lines_give_the_stage_the_file_and_a_download_speed():
    n = PipNote()
    n.feed("Collecting spacy>=3.8", 0)
    assert n.snapshot()["stage"] == "Looking up" and n.snapshot()["file"] == "spacy>=3.8"
    n.feed("Downloading https://files.example/x/spacy-3.8.18-cp312-cp312-manylinux.whl (30 MB)", 1)
    assert n.snapshot()["file"] == "spacy-3.8.18-cp312-cp312-manylinux.whl" and n.snapshot()["stage"] == "Downloading"
    n.feed("Progress 0 of 30000000", 1.0)
    n.feed("Progress 5000000 of 30000000", 2.0)
    snap = n.snapshot()
    assert snap["done"] == 5000000 and snap["total"] == 30000000 and snap["speed"] == 5000000
    n.feed("Installing collected packages: spacy", 9)
    assert n.snapshot()["stage"] == "Installing" and n.snapshot()["speed"] == 0


def test_unknown_lines_change_nothing():
    n = PipNote()
    assert n.feed("  Preparing metadata (pyproject.toml): started", 0) is False
