"""Shot camera on this computer: the shortcut texts the run was built from, so a cut can tell where one ended."""

KIND = "shot_camera"


def prepare(run):
    pieces = []
    try:
        from core import shortcuts
        for sc in shortcuts.listing():
            if sc.enabled:
                pieces.extend(r.strip() for r in sc.replacements if len(r.strip()) >= 15)
    except Exception:                                      # noqa: BLE001 -- no library: nothing is split, times still come
        pass
    return {"pieces": sorted(set(pieces), key=len, reverse=True)}, {}
