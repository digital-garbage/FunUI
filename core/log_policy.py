"""Process-wide console detail, selected once at startup. Job metadata stays intact."""

xverbose = False


def add_flag(parser):
    parser.add_argument("--xverbose", action="store_true", help="show detailed generation, module and transfer diagnostics")


def detail(logger, *args):
    if xverbose:
        logger.info(*args)


def alert(note):
    return any(word in note for word in ("NOTHING", "left out", "without a place", "not applied"))


def steering_report(text):
    return text.startswith(("Steering applied,", "Steering skipped,", "Steering unconfirmed,"))


def generation_report(text):
    return steering_report(text) or text.startswith(("Camera applied,", "Camera unchanged,", "Camera skipped,"))
