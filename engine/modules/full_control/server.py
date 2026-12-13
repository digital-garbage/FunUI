WARNING = "full control is ON: settings that look wrong are not stopped or guarded, and any consequences of them are yours. A size the model cannot take, or a clip bigger than the whole memory, is still refused"


def is_on(manifest) -> bool:
    """Whether this job asked for full control (the one place that decides what "on" means)."""
    return bool(((manifest or {}).get("settings") or {}).get("full_control", {}).get("enabled", False))


def load(run) -> None:
    run.note(WARNING)
