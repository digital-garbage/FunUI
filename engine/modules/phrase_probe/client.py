"""Phrase probe on this computer: whether recording is on for the run being sent, and where the latest result is kept."""

import json
import time

KIND = None                       # nothing is paired with ratings: the result is a measurement, kept apart


def _dir():
    from client import taste
    return taste.ROOT.parent


def switch_file():
    return _dir() / "phrase_probe.enabled"


def latest_file():
    return _dir() / "phrase_probe.latest.json"


def enabled() -> bool:
    try:
        return switch_file().read_text().strip() == "1"
    except OSError:
        return False


def set_enabled(on: bool) -> bool:
    path = switch_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("1" if on else "0")
    return bool(on)


def prepare(run):
    if not enabled():
        raise LookupError("recording is off")
    return {"record": True}, {}


def received(job_id, arrays):
    """The server's maps (phrase x [read, response] x block) as the latest result."""
    maps, blocks, tokens = arrays.get("map"), arrays.get("blocks"), arrays.get("tokens")
    if maps is None or blocks is None or tokens is None:
        return
    clean = lambda v: None if v != v else float(v)       # noqa: E731
    result = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "blocks": [int(b) for b in blocks], "model_calls": int(arrays["calls"][0]) if "calls" in arrays else 0,
              "phrases": [{"phrase": i + 1, "tokens": int(tokens[i]), "read": [clean(v) for v in maps[i, 0]], "response": [clean(v) for v in maps[i, 1]]}
                          for i in range(maps.shape[0])]}
    path = latest_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(path)


def latest():
    try:
        return json.loads(latest_file().read_text())
    except (OSError, ValueError):
        return None


def clear() -> None:
    try:
        latest_file().unlink()
    except OSError:
        pass


def peaks(res, top=5):
    """Per phrase: the blocks that read it most, and where its response grows most."""
    out = []
    for p in (res or {}).get("phrases", []):
        blocks = res.get("blocks", [])
        read = [(b, v) for b, v in zip(blocks, p["read"]) if v is not None]
        resp = [(b, v) for b, v in zip(blocks, p["response"]) if v is not None]
        inc = [(b1, v1 - v0) for (_b0, v0), (b1, v1) in zip(resp, resp[1:])]
        out.append({"phrase": p["phrase"], "tokens": p["tokens"], "read_top": sorted(read, key=lambda t: -t[1])[:top],
                    "response_growth_top": sorted(inc, key=lambda t: -t[1])[:top], "response_final": resp[-1][1] if resp else None})
    return out
