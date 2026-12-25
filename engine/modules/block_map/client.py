"""Block map on this computer: the saved maps and the profile switch live here, with the person (a backend, a rental especially,
is not the place they are kept). Every run is sent with the maps and the switch; a profile run hands its map back."""

import json
import re

MAP = re.compile(r"^(\d+)_blocks\.json$")


def folder():
    from client import taste
    return taste.ROOT.parent / "block_map"


def _switch():
    return folder().parent / "block_map.enabled"


def _problem_file():
    return folder().parent / "block_map.problem"


def enabled() -> bool:
    try:
        return _switch().read_text().strip() == "1"
    except OSError:
        return False


def set_enabled(on: bool) -> bool:
    _switch().parent.mkdir(parents=True, exist_ok=True)
    _switch().write_text("1" if on else "0")
    if on:
        _problem_file().unlink(missing_ok=True)
    return bool(on)


def problem():
    try:
        return _problem_file().read_text() or None
    except OSError:
        return None


def maps() -> dict:
    out = {}
    for path in sorted(folder().glob("*_blocks.json")) if folder().exists() else []:
        m = MAP.match(path.name)
        if not m:
            continue
        try:
            out[m.group(1)] = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return out


def load(n):
    return maps().get(str(int(n)))


def clear() -> None:
    for path in list(folder().glob("*_blocks.json")) if folder().exists() else []:
        try:
            path.unlink()
        except OSError:
            pass


def prepare(run):
    return {"maps": maps(), "profile": enabled()}, {}


def received(job_id, arrays, key=None):
    """A profile run's map is saved here and the switch goes off (one profile per switch); a run that measured nothing says why."""
    got = arrays.get("map")
    if got is not None:
        res = json.loads(bytes(got.astype("uint8").tobytes()).decode("utf-8"))
        folder().mkdir(parents=True, exist_ok=True)
        path = folder() / f"{int(res['blocks'])}_blocks.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(path)
        set_enabled(False)
        _problem_file().unlink(missing_ok=True)
    why = arrays.get("problem")
    if why is not None:
        _problem_file().parent.mkdir(parents=True, exist_ok=True)
        _problem_file().write_text(bytes(why.astype("uint8").tobytes()).decode("utf-8"))
