WARNING = "full control is ON: settings that look wrong are not stopped or guarded, and any consequences of them are yours. A size the model cannot take is still refused"


def load(run) -> None:
    run.note(WARNING)
