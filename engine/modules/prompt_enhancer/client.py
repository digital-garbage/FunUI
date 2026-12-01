"""Prompt enhancer on this computer: the shortcuts it is told to read, and the lorebook files, travel with the run.

A backend elsewhere (a rental) has neither this computer's shortcut library nor its files, so they are read here and sent
inside the job request. Nothing is kept on the backend.
"""


def prepare(run):
    lines = lambda s: [x.strip() for x in str(s or "").splitlines() if x.strip()]    # noqa: E731
    names, paths = lines(run.settings.get("shortcuts")), lines(run.settings.get("lorebooks"))
    sent = {"sent": True, "shortcuts": [], "files": {}}
    if names:
        try:
            from core import shortcuts
            library = {s.name.lower(): s for s in shortcuts.listing()}
        except Exception as exc:                          # noqa: BLE001 -- no library here: the enhancer is told so below
            library = {}
            run.note(f"the shortcut library could not be read here ({type(exc).__name__}: {exc})")
        for name in names:
            found = library.get(name.lower())
            if found is None:
                run.note(f"reference shortcut {name!r} is not in this computer's library; skipped")
            else:
                sent["shortcuts"].append(found.to_dict())
    import json
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                sent["files"][path] = json.load(fh)
        except (OSError, ValueError) as exc:
            run.note(f"reference file {path} could not be read here: {exc}")
    if sent["shortcuts"] or sent["files"]:
        run.note(f"sent {len(sent['shortcuts'])} shortcut(s) and {len(sent['files'])} file(s) for the model to read")
    return sent, {}
