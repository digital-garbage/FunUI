"""Block influence on this computer: whether recording is on for the run being sent. The switch is a file beside the Taste keys."""

KIND = "block_influence"


def switch_file():
    from client import taste
    return taste.ROOT.parent / "block_influence.enabled"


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
        return {"record": False}, {}
    if run.taste is None:
        raise LookupError("recording is on but no Taste key is set, so nothing is measured or kept: set a Taste key")
    return {"record": True}, {}
