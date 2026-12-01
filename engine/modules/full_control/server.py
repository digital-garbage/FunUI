WARNING = "full control is ON: nothing is being refused or guarded, and any consequences of these settings are yours"


def is_on(manifest) -> bool:
    """Whether this job asked for full control (the one place that decides what "on" means)."""
    return bool(((manifest or {}).get("settings") or {}).get("full_control", {}).get("enabled", False))


def load(run) -> None:
    run.note(WARNING)
