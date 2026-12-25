"""The install script's download progress: the lines it prints, the hash check, and the plan it reads from pip's report."""

import hashlib
import importlib.util
import io
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("pip_progress", Path(__file__).resolve().parents[2] / "tools" / "pip_progress.py")
pp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pp)


@pytest.fixture
def server(tmp_path):
    (tmp_path / "pkg-1.0-py3-none-any.whl").write_bytes(b"x" * 3_500_000)
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/pkg-1.0-py3-none-any.whl"
    httpd.shutdown()


def test_the_progress_line_names_the_package_the_percent_and_the_speed():
    assert pp.line(3, 41, "torch 2.9.0", 812_000_000, 300_000_000, 54_200_000) == "Package 3 of 41 (torch 2.9.0, 812 MB): 36% ready, 54.2 MB/s"
    assert "MB/s" in pp.line(1, 2, "x 1", 0, 5_000_000, 1_000_000) and "%" not in pp.line(1, 2, "x 1", 0, 5_000_000, 1_000_000)


def test_download_writes_the_file_and_prints_a_line_per_tenth_in_a_log(server, tmp_path):
    out = io.StringIO()
    target = tmp_path / "got.whl"
    pp.download(server, target, hashlib.sha256(b"x" * 3_500_000).hexdigest(), 2, 5, "pkg 1.0", out=out, tty=False)
    assert target.read_bytes() == b"x" * 3_500_000
    lines = out.getvalue().strip().splitlines()
    assert lines[-1].startswith("Package 2 of 5 (pkg 1.0, 3.5 MB): 100% ready")
    assert not list(tmp_path.glob("*.part"))


def test_a_wrong_hash_is_an_error_and_leaves_no_file(server, tmp_path):
    target = tmp_path / "bad.whl"
    with pytest.raises(RuntimeError, match="did not download correctly"):
        pp.download(server, target, "0" * 64, 1, 1, "pkg 1.0", out=io.StringIO(), tty=False)
    assert not target.exists() and not list(tmp_path.glob("bad.whl*"))


def test_plan_reads_pips_report():
    report = {"install": [{"metadata": {"name": "six", "version": "1.17.0"},
                           "download_info": {"url": "https://x/six-1.17.0-py2.py3-none-any.whl", "archive_info": {"hashes": {"sha256": "ab"}}}},
                          {"metadata": {"name": "old", "version": "1"},
                           "download_info": {"url": "https://x/old-1.tar.gz", "archive_info": {"hash": "sha256=cd"}}}]}
    assert pp.plan(report) == [("six", "1.17.0", "https://x/six-1.17.0-py2.py3-none-any.whl", "ab"), ("old", "1", "https://x/old-1.tar.gz", "cd")]
    assert pp.file_name("https://x/a%2Bb-1-py3-none-any.whl?x=1") == "a+b-1-py3-none-any.whl"


def test_a_failed_download_falls_back_to_pips_own_install(monkeypatch, tmp_path, capsys):
    """The helper promises pip's own bar when anything goes wrong before the install: a refused wheel must not end the install."""
    items = [("pkg", "1.0", "http://127.0.0.1:9/pkg-1.0-py3-none-any.whl", "0" * 64)]
    calls = []

    def fake_pip(*args, quiet=True):
        calls.append(args)
        if "--dry-run" in args:
            Path(args[args.index("--report") + 1]).write_text("{}")
        return 0

    monkeypatch.setattr(pp, "pip", fake_pip)
    monkeypatch.setattr(pp, "plan", lambda _report: items)
    monkeypatch.setattr(pp, "download", lambda *a, **k: (_ for _ in ()).throw(OSError("503")))
    assert pp.main(["--downloads", str(tmp_path / "w"), "pkg"]) == 0
    assert any("--progress-bar" in c for c in calls)
    assert "A download failed" in capsys.readouterr().out
