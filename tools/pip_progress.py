#!/usr/bin/env python3
"""pip install, with a progress line for every package: "Package 3 of 41 (torch 2.9.0, 812 MB): 37% ready, 54.2 MB/s".

    python tools/pip_progress.py [--index-url URL] [--downloads DIR] (-r requirements.txt | package ...)

It asks pip what it would install (`pip install --dry-run --report`, which installs nothing), downloads each wheel itself with a
progress line, checks the hash pip gave, and then has pip install the downloaded files without looking anything up again. A package
that is not a wheel (a source package) goes to pip as it is, since pip has to build it anyway. If pip cannot give a report (an
old pip) or anything goes wrong before the first install, the same install runs with pip's own progress bar.
Standard library only, so it runs with any Python that has pip.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlparse

CHUNK = 1 << 20


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}" if n < 100 else f"{n:.0f} {unit}"
        n /= 1000
    return f"{n:.0f} GB"


def line(index: int, total: int, label: str, size: int, done: int, speed: float) -> str:
    """The progress line of one download. `size` 0 means the server did not say how big it is."""
    head = f"Package {index} of {total} ({label}{', ' + human(size) if size else ''})"
    if not size:
        return f"{head}: {human(done)} ready, {speed / 1e6:.1f} MB/s"
    return f"{head}: {min(100, int(100 * done / size))}% ready, {speed / 1e6:.1f} MB/s"


def plan(report: dict) -> list:
    """[(name, version, url, sha256 or '')] for what pip would install, in its order."""
    out = []
    for item in report.get("install", []):
        meta, info = item["metadata"], item["download_info"]
        sha = (info.get("archive_info", {}).get("hashes", {}) or {}).get("sha256", "")
        if not sha:
            old = info.get("archive_info", {}).get("hash", "")
            sha = old.split("=", 1)[1] if old.startswith("sha256=") else ""
        out.append((meta["name"], meta["version"], info["url"], sha))
    return out


def file_name(url: str) -> str:
    return unquote(Path(urlparse(url).path).name)


def download(url: str, target: Path, sha256: str, index: int, total: int, label: str, out=sys.stdout, tty=None) -> None:
    """Downloads url to target (through a .part file), showing progress; raises when the hash does not match."""
    tty = out.isatty() if tty is None else tty
    request = urllib.request.Request(url, headers={"User-Agent": "FunUI-install"})
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    try:
        _stream(request, part, digest, tty, out, index, total, label)
    except BaseException:
        part.unlink(missing_ok=True)                           # a download that broke off leaves nothing behind
        raise
    if sha256 and digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{target.name} did not download correctly (its hash is not the one pip expected)")
    part.replace(target)


def _stream(request, part, digest, tty, out, index, total, label) -> None:
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
        size = int(response.headers.get("Content-Length") or 0)
        done, began, shown, last_step = 0, time.monotonic(), 0.0, -1
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            now = time.monotonic()
            speed = done / max(now - began, 1e-6)
            if tty and now - shown >= 0.25:
                out.write("\r" + line(index, total, label, size, done, speed) + "\033[K")
                out.flush()
                shown = now
            elif not tty and size and done < size and int(10 * done / size) > last_step:       # a log file: a line for every tenth
                last_step = int(10 * done / size)
                out.write(line(index, total, label, size, done, speed) + "\n")
                out.flush()
    speed = done / max(time.monotonic() - began, 1e-6)
    out.write(("\r" if tty else "") + line(index, total, label, size or done, done, speed) + ("\033[K\n" if tty else "\n"))
    out.flush()


def pip(*args, quiet=True) -> int:
    return subprocess.call([sys.executable, "-m", "pip", *args, *(["--quiet"] if quiet else [])])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-url")
    ap.add_argument("--downloads", default=None)
    ap.add_argument("-r", dest="requirements")
    ap.add_argument("-c", dest="constraints")
    ap.add_argument("packages", nargs="*")
    args = ap.parse_args(argv)
    wanted = ["-r", args.requirements] if args.requirements else []
    wanted += args.packages
    index = ["--index-url", args.index_url] if args.index_url else []
    if args.constraints:
        index += ["-c", args.constraints]                 # what is installed stays as it is

    print("Working out what to download...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        report_file = os.path.join(tmp, "report.json")
        code = pip("install", "--dry-run", "--report", report_file, *index, *wanted)
        if code != 0 or not os.path.exists(report_file):
            print("(pip could not list the packages first; installing with pip's own progress bar.)", flush=True)
            return pip("install", "--progress-bar", "on", *index, *wanted, quiet=False)
        with open(report_file) as f:
            items = plan(json.load(f))
    if not items:
        print("Everything is installed already.")
        return 0

    folder = Path(args.downloads) if args.downloads else Path(tempfile.mkdtemp(prefix="funui-wheels-"))
    folder.mkdir(parents=True, exist_ok=True)
    wheels, others = [], []
    try:
        try:
            _fetch_all(items, folder, wheels, others)
        except Exception as exc:  # noqa: BLE001  a failed download (network, hash) falls back to pip, which retries and resumes by itself
            print(f"(A download failed: {exc}. Installing with pip's own progress bar instead.)", flush=True)
            return pip("install", "--progress-bar", "on", *index, *wanted, quiet=False)
        print("Installing...", flush=True)
        if wheels and pip("install", "--no-index", "--no-deps", *wheels) != 0:
            return 1
        if others and pip("install", "--no-deps", *others) != 0:
            return 1
    finally:
        for w in wheels:
            Path(w).unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass
    return 0


def _fetch_all(items, folder, wheels, others) -> None:
    for n, (name, version, url, sha) in enumerate(items, 1):
        if not file_name(url).endswith(".whl"):
            others.append(url)
            print(f"Package {n} of {len(items)} ({name} {version}): built by pip", flush=True)
            continue
        target = folder / file_name(url)
        if target.exists():
            print(f"Package {n} of {len(items)} ({name} {version}): already downloaded", flush=True)
        else:
            download(url, target, sha, n, len(items), f"{name} {version}")
        wheels.append(str(target))


if __name__ == "__main__":
    sys.exit(main())
