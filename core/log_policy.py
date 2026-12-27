"""Process-wide console detail, selected once at startup. Job metadata stays intact."""

import re

xverbose = False


def add_flag(parser):
    parser.add_argument("--xverbose", action="store_true", help="write more to the log: every step, module and file transfer, to find out why something goes wrong")


def detail(logger, *args):
    if xverbose:
        logger.info(*args)


# What a line says when something went wrong or FunUI did less than asked. Such a line shows without --xverbose too.
_PROBLEMS = re.compile(
    r"NOTHING|NOT applied|(?i:left out|without a place|not applied|failed|\berror\b|could not|cannot|unreadable|ran out of|not enough memory|"
    r"turned off|slower|plain path|not used|was not|not kept|not measured|without it|went on with|goes on without|runs without|instead(?! of)|"
    r"never sparsified|not on the backend|no Triton|skipped(?:[;:]| a |$)|dropped|text only|did not|refused|stays on one card|used whole|"
    r"empty boxes|as written|no watermark)")


def alert(note):
    return bool(_PROBLEMS.search(note))


def steering_report(text):
    return text.startswith(("Steering applied,", "Steering skipped,", "Steering unconfirmed,"))


def generation_report(text):
    return steering_report(text) or text.startswith(("Camera applied,", "Camera unchanged,", "Camera skipped,", "Layers: ", "Ideas added", "Idea words", "Ideas: ", "State persistence"))
