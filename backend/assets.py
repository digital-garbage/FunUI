"""The asset store: every file the server holds, named by its sha256.

Uploads come in chunks (well under the 100 MB a Cloudflare tunnel accepts) and
can resume: the server keeps the part it has and says how far it got. A file
joins the store only when its whole content hashes to the name it was sent
under, so a wrong or cut-short upload never becomes an asset.
"""

import hashlib
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Optional

SHA = re.compile(r"^[0-9a-f]{64}$")
MAX_CHUNK = 64 * 1024 * 1024


class AssetError(ValueError):
    """An upload the store refuses, with the reason."""


class Assets:
    def __init__(self, root: Path):
        """`<root>/store` keeps Media bin files and results (they survive every restart);
        `<root>/temp` holds unfinished uploads and a job's in-between files ("Restart and clean" empties it)."""
        self.root = Path(root)
        self.files = self.root / "store"
        self.temp = self.root / "temp"
        self.parts = self.temp / "uploads"
        self.unfinished = self.root / "state" / "unfinished"       # an empty file per stored piece of a run that still goes on
        self.files.mkdir(parents=True, exist_ok=True)
        self.parts.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def check_name(sha: str) -> str:
        if not isinstance(sha, str) or not SHA.match(sha):
            raise AssetError("An asset is named by its sha256: 64 lowercase hexadecimal characters.")
        return sha

    def path(self, sha: str) -> Path:
        self.check_name(sha)
        return self.files / sha[:2] / sha

    def has(self, sha: str) -> bool:
        return self.path(sha).is_file()

    def size(self, sha: str) -> Optional[int]:
        p = self.path(sha)
        return p.stat().st_size if p.is_file() else None

    def received(self, sha: str) -> int:
        """How many bytes of an unfinished upload the server already has (where to resume)."""
        p = self.parts / self.check_name(sha)
        return p.stat().st_size if p.is_file() else 0

    def put(self, data: bytes, kind: str = "") -> str:
        """Store bytes the server made itself (a result). Returns the sha256."""
        sha = hashlib.sha256(data).hexdigest()
        target = self.path(sha)
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{sha}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                tmp.write_bytes(data)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)              # a full disk leaves nothing behind
        return sha

    def discard(self, sha: str) -> None:
        """Drop a stored result the server no longer needs (an earlier, shorter version of a growing video, a result the app has)."""
        try:
            self.path(sha).unlink(missing_ok=True)
        except (AssetError, OSError):
            pass

    def note_piece(self, sha: str) -> None:
        """`sha` is a piece of a run that still goes on: should the server be ended before the run is, the next start drops it."""
        try:
            self.unfinished.mkdir(parents=True, exist_ok=True)
            (self.unfinished / self.check_name(sha)).touch()
        except OSError:
            pass                                             # it then stays until the person cleans the store

    def settle_pieces(self, shas) -> None:
        """The run has ended: its pieces are part of a result by now, or gone."""
        for sha in shas:
            try:
                (self.unfinished / self.check_name(sha)).unlink(missing_ok=True)
            except (AssetError, OSError):
                pass

    def drop_unfinished(self, keep) -> int:
        """At the start: pieces of runs that were cut off with the server go, except what a finished job holds (`keep`). -> how many"""
        left = [p.name for p in self.unfinished.iterdir()] if self.unfinished.is_dir() else []
        for sha in left:
            if sha not in keep:
                self.discard(sha)
        self.settle_pieces(left)
        return len(left)

    def put_file(self, source, kind: str = "") -> str:
        """Store a file the server made itself without reading it all into memory (the file is moved into the store). Returns the sha256."""
        source = Path(source)
        digest = hashlib.sha256()
        with open(source, "rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(block)
        sha = digest.hexdigest()
        target = self.path(sha)
        if target.is_file():
            source.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{sha}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                shutil.move(str(source), tmp)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        return sha

    def write_chunk(self, sha: str, offset: int, chunk: bytes, total: int) -> int:
        """Add one chunk of an upload at `offset`. Returns the bytes now held; the asset is done when that equals `total`."""
        self.check_name(sha)
        if self.has(sha):
            return self.size(sha)
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise AssetError("The upload must say the file's full size.")
        if len(chunk) > MAX_CHUNK:
            raise AssetError(f"A chunk may hold at most {MAX_CHUNK // (1024 * 1024)} MB.")
        with self._lock:
            part = self.parts / sha
            have = part.stat().st_size if part.is_file() else 0
            if offset != have:
                raise AssetError(f"The upload continues at byte {have}, not {offset}.")
            if have + len(chunk) > total:
                raise AssetError("The chunk runs past the file's size.")
            with open(part, "ab") as f:
                f.write(chunk)
            have += len(chunk)
            if have < total:
                return have
            digest = hashlib.sha256()
            with open(part, "rb") as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != sha:
                part.unlink()
                raise AssetError("The uploaded file does not match its sha256, so it was thrown away. Send it again.")
            target = self.path(sha)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, target)
            return have

    def usage(self) -> dict:
        """How many files the store holds and the room they take."""
        files = total = 0
        for p in self.files.rglob("*"):
            try:
                if p.is_file():
                    files, total = files + 1, total + p.stat().st_size
            except OSError:
                pass                                     # went while it was being counted
        return {"files": files, "bytes": total}

    def clean_store(self, only: Optional[list] = None) -> dict:
        """Empty the store, or delete the files named in `only`. A file a later run needs is sent again. Returns what went and what is left (a
        file that could not be deleted)."""
        before = self.usage()
        for sha in only or ():
            self.discard(sha)
        if only is None:
            with self._lock:
                for folder in list(self.files.iterdir()):
                    shutil.rmtree(folder, ignore_errors=True)
                self.files.mkdir(parents=True, exist_ok=True)
        left = self.usage()
        return {"removed": before["files"] - left["files"], "freed": before["bytes"] - left["bytes"], **left}

    def clean_temp(self) -> int:
        """Empty the temp folder only. Returns how many files went. The store is never touched."""
        import shutil
        count = sum(1 for p in self.temp.rglob("*") if p.is_file()) if self.temp.exists() else 0
        with self._lock:
            shutil.rmtree(self.temp, ignore_errors=True)
            self.parts.mkdir(parents=True, exist_ok=True)
        return count
